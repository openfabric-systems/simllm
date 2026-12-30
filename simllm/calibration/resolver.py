"""Pure total online operation-to-service-entry resolver for compact device models."""

from __future__ import annotations

from collections.abc import Mapping

from simllm.calibration.bindings import (
    IMPLEMENTATION_SELECTOR_SCHEMA,
    DeviceDispatchContext,
    ImplementationSelector,
    ResolutionSource,
    ResolvedOperationServiceBinding,
    ResolvedOperationServiceBindingSet,
    validate_resolved_operation_bindings,
)
from simllm.calibration.canonical import canonical_sha256
from simllm.calibration.graph_identity import unbound_execution_graph_record
from simllm.calibration.store import ObjectStore
from simllm.compute.device_model import (
    DEVICE_MODEL_SCHEMA,
    DeviceModel,
    ShapeSchema,
    ShapeVector,
)
from simllm.compute.device_model_io import device_model_from_obj
from simllm.core.execution import (
    CollectiveWork,
    ComputeWork,
    ExecutionGraph,
)
from simllm.core.execution_io import (
    operation_participant_ranks,
    validate_execution_graph,
)


class OperationServiceResolver:
    """Resolve one immutable total ResolvedOperationServiceBindingSet per graph."""

    @staticmethod
    def resolve(
        graph: ExecutionGraph,
        selected_device_models: Mapping[str, DeviceModel] | None,
        dispatch_context: DeviceDispatchContext,
        *,
        selectors_by_sha256: Mapping[str, ImplementationSelector] | None = None,
        store: ObjectStore | None = None,
        dispatch_context_sha256: str | None = None,
    ) -> ResolvedOperationServiceBindingSet:
        if not isinstance(graph, ExecutionGraph):
            raise TypeError("graph: expected ExecutionGraph")
        if not isinstance(dispatch_context, DeviceDispatchContext):
            raise TypeError("dispatch_context: expected DeviceDispatchContext")
        if store is not None and not isinstance(store, ObjectStore):
            raise TypeError("store: expected ObjectStore or None")

        validate_execution_graph(graph)
        graph_record = unbound_execution_graph_record(graph)
        instance_graph_sha256 = graph_record.record_id
        if dispatch_context.instance_graph_sha256 != instance_graph_sha256:
            raise ValueError(
                "dispatch_context.instance_graph_sha256 disagrees with live graph"
            )

        computed_ctx_sha = canonical_sha256(dispatch_context.to_obj())
        if (
            dispatch_context_sha256 is not None
            and dispatch_context_sha256 != computed_ctx_sha
        ):
            raise ValueError(
                "dispatch_context_sha256 disagrees with canonical dispatch_context"
            )

        participant_ranks: set[int] = set()
        for operation in graph.operations:
            participant_ranks.update(operation_participant_ranks(operation))
        if participant_ranks:
            dispatch_context.validate_graph_ranks(participant_ranks)

        provided_models = dict(selected_device_models or {})
        provided_selectors = dict(selectors_by_sha256 or {})

        models_by_instance: dict[str, tuple[DeviceModel, str]] = {}
        selectors_by_instance: dict[str, ImplementationSelector] = {}
        schemas_by_instance: dict[str, dict[str, ShapeSchema]] = {}
        entries_by_instance: dict[str, dict[tuple[str, ShapeVector], str]] = {}

        for selection in dispatch_context.selected_device_models:
            model = provided_models.get(selection.device_instance_id)
            if model is None:
                model = provided_models.get(selection.device_model_sha256)
            if model is None:
                if store is None:
                    raise ValueError(
                        f"missing DeviceModel for {selection.device_instance_id!r} "
                        "and no ObjectStore was supplied"
                    )
                model_obj = store.read(
                    selection.device_model_sha256,
                    expected_schema=DEVICE_MODEL_SCHEMA,
                )
                model = device_model_from_obj(model_obj.value)
            if not isinstance(model, DeviceModel):
                raise TypeError("selected_device_models values must be DeviceModel")
            if model.device_model_id != selection.device_model_id:
                raise ValueError(
                    f"selected device_model_id {selection.device_model_id!r} "
                    f"disagrees with DeviceModel {model.device_model_id!r}"
                )
            actual_model_sha = canonical_sha256(model.to_obj())
            if actual_model_sha != selection.device_model_sha256:
                raise ValueError(
                    f"selected device_model_sha256 {selection.device_model_sha256!r} "
                    f"disagrees with canonical DeviceModel {actual_model_sha!r}"
                )
            if (
                selection.dispatch_signature_sha256
                not in model.dispatch_signature_sha256s
            ):
                raise ValueError(
                    "selected dispatch_signature_sha256 is not supported by DeviceModel"
                )
            reg_sha = canonical_sha256(model.resource_registry.to_obj())
            model.validate_registry_sha256(reg_sha)

            selector = provided_selectors.get(model.implementation_selector_sha256)
            if selector is None:
                if store is None:
                    raise ValueError(
                        "missing ImplementationSelector "
                        f"{model.implementation_selector_sha256!r} and no ObjectStore"
                    )
                sel_obj = store.read(
                    model.implementation_selector_sha256,
                    expected_schema=IMPLEMENTATION_SELECTOR_SCHEMA,
                )
                selector = ImplementationSelector.from_obj(sel_obj.value)
            if not isinstance(selector, ImplementationSelector):
                raise TypeError(
                    "selectors_by_sha256 values must be ImplementationSelector"
                )
            if canonical_sha256(selector.to_obj()) != model.implementation_selector_sha256:
                raise ValueError(
                    "ImplementationSelector canonical digest disagrees with DeviceModel"
                )
            if selector.device_kind_id != model.device_kind_id:
                raise ValueError(
                    "ImplementationSelector.device_kind_id disagrees with DeviceModel"
                )

            models_by_instance[selection.device_instance_id] = (
                model,
                selection.device_model_sha256,
            )
            selectors_by_instance[selection.device_instance_id] = selector
            schemas_by_instance[selection.device_instance_id] = {
                schema.shape_schema_id: schema for schema in model.shape_schemas
            }
            entries_by_instance[selection.device_instance_id] = {
                record.entry.key: record.service_entry_id
                for record in model.service_entries
            }

        bindings: list[ResolvedOperationServiceBinding] = []
        expected_keys: list[tuple[str, str, int]] = []
        op_rank_by_id: dict[str, int] = {}

        for operation in graph.operations:
            work = operation.work
            if isinstance(work, CollectiveWork):
                continue
            if not isinstance(work, ComputeWork):
                msg = (
                    f"noncollective operation {operation.operation_id!r} of kind "
                    f"{type(work).__name__} has no version-1 operation service selector"
                )
                raise TypeError(msg)
            work.require_executable()
            device_instance_id = dispatch_context.device_for_rank(operation.rank)
            _, model_sha = models_by_instance[device_instance_id]
            selector = selectors_by_instance[device_instance_id]
            schema_map = schemas_by_instance[device_instance_id]
            entry_map = entries_by_instance[device_instance_id]

            config_map: dict[str, object] = {}
            for key, value in work.config:
                if key in config_map:
                    raise ValueError(
                        f"ComputeWork.config on {operation.operation_id!r} has "
                        f"duplicate key {key!r}"
                    )
                config_map[key] = value

            matched_rules = [
                rule
                for rule in selector.rules
                if rule.matches(kernel=work.kernel, config=config_map)
            ]
            if not matched_rules:
                raise ValueError(
                    f"no ImplementationSelector rule matched operation "
                    f"{operation.operation_id!r} (kernel={work.kernel!r})"
                )
            if len(matched_rules) > 1:
                matched_ids = [rule.rule_id for rule in matched_rules]
                raise ValueError(
                    f"ambiguous ImplementationSelector rules {matched_ids} matched "
                    f"operation {operation.operation_id!r}"
                )
            rule = matched_rules[0]
            shape_schema = schema_map.get(rule.shape_schema_id)
            if shape_schema is None:
                raise ValueError(
                    f"rule {rule.rule_id!r} references unknown shape_schema_id "
                    f"{rule.shape_schema_id!r}"
                )
            shape_values: list[int] = []
            for cfg_key in rule.shape_config_keys:
                if cfg_key not in config_map:
                    raise ValueError(
                        f"operation {operation.operation_id!r} is missing shape "
                        f"config key {cfg_key!r}"
                    )
                raw_val = config_map[cfg_key]
                if type(raw_val) is not int:
                    raise ValueError(
                        f"operation {operation.operation_id!r} config key {cfg_key!r} "
                        "must be an integer"
                    )
                shape_values.append(raw_val)
            shape_vector = ShapeVector(
                shape_schema_id=rule.shape_schema_id,
                values=tuple(shape_values),
            )
            shape_schema.validate_vector(
                shape_vector,
                f"operation[{operation.operation_id!r}].shape_vector",
            )
            service_entry_id = entry_map.get(
                (rule.implementation_ref.implementation_id, shape_vector)
            )
            if service_entry_id is None:
                raise ValueError(
                    f"no DeviceServiceEntry in model {model_sha[:12]} for "
                    f"implementation {rule.implementation_ref.implementation_id!r} "
                    f"and shape {shape_vector.to_obj()}"
                )

            binding = ResolvedOperationServiceBinding(
                instance_graph_sha256=instance_graph_sha256,
                operation_id=operation.operation_id,
                launch_ordinal=0,
                device_instance_id=device_instance_id,
                device_model_sha256=model_sha,
                semantic_key=rule.semantic_key,
                shape_vector=shape_vector,
                implementation_ref=rule.implementation_ref,
                service_entry_id=service_entry_id,
                resolution_source=ResolutionSource.SELECTOR,
                observed_implementation_binding_sha256=None,
            )
            bindings.append(binding)
            expected_keys.append((instance_graph_sha256, operation.operation_id, 0))
            op_rank_by_id[operation.operation_id] = operation.rank

        result = ResolvedOperationServiceBindingSet(
            instance_graph_sha256=instance_graph_sha256,
            dispatch_context_sha256=computed_ctx_sha,
            bindings=tuple(bindings),
        )
        validate_resolved_operation_bindings(
            result,
            expected_keys=tuple(expected_keys),
            operation_rank_by_id=op_rank_by_id,
            dispatch_context=dispatch_context,
        )
        return result


__all__ = ["OperationServiceResolver"]
