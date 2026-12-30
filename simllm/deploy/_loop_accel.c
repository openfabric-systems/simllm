/* CPython C-API steady-loop engine for SurrogateServingLoop (DEPLOY-19, DEPLOY-21). */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#if PY_VERSION_HEX < 0x030c0000
#include <structmember.h>
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    REQ_PENDING = 0,
    REQ_WAITING = 1,
    REQ_RUNNING = 2,
    REQ_PREEMPTED = 3,
    REQ_FINISHED = 4
};

enum {
    KV_BIND_PREFIX = 0,
    KV_RESERVE = 1,
    KV_TOUCH = 2,
    KV_RETAIN = 3,
    KV_EVICT = 4,
    KV_ALLOCATE = 5,
    KV_WRITE = 6,
    KV_RELEASE = 7,
    KV_FREE = 8,
    KV_RECOMPUTE = 9
};

enum {
    CAUSE_NONE = 0,
    CAUSE_PREFIX_CAPACITY = 1,
    CAUSE_SCHEDULER_RECOMPUTE = 2,
    CAUSE_REQUEST_RELEASE = 3
};

#define INT_CACHE_MAX 4096
static PyObject *g_int_cache[INT_CACHE_MAX + 1];
static PyObject *g_str_step_index = NULL;
static PyObject *g_str_step_lat = NULL;
static PyObject *g_str_comp_at = NULL;
static PyObject *g_str_priv_now_ps = NULL;

typedef struct {
    int64_t arrived;
    int64_t prio;
    int32_t lex;
    int32_t prompt_len;
    int32_t out_cap;
    int32_t gate_order;
    int32_t hash_off;
    int32_t hash_len;
} ReqMeta;

typedef struct {
    int32_t *data;
    int32_t len;
    int32_t cap;
} IntVec;

static int ivec_push(IntVec *v, int32_t val) {
    if (v->len == v->cap) {
        int32_t ncap = v->cap ? v->cap * 2 : 8;
        int32_t *nd = (int32_t *)realloc(v->data, (size_t)ncap * sizeof(int32_t));
        if (!nd) return -1;
        v->data = nd;
        v->cap = ncap;
    }
    v->data[v->len++] = val;
    return 0;
}

static int ivec_extend(IntVec *v, const int32_t *vals, int32_t n) {
    if (n <= 0) return 0;
    if (v->len + n > v->cap) {
        int32_t ncap = v->cap ? v->cap : 8;
        while (ncap < v->len + n) ncap *= 2;
        int32_t *nd = (int32_t *)realloc(v->data, (size_t)ncap * sizeof(int32_t));
        if (!nd) return -1;
        v->data = nd;
        v->cap = ncap;
    }
    memcpy(v->data + v->len, vals, (size_t)n * sizeof(int32_t));
    v->len += n;
    return 0;
}

static void ivec_remove_one(IntVec *v, int32_t val) {
    for (int32_t i = 0; i < v->len; ++i) {
        if (v->data[i] == val) {
            memmove(v->data + i, v->data + i + 1, (size_t)(v->len - i - 1) * sizeof(int32_t));
            v->len -= 1;
            return;
        }
    }
}

typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
} ByteBuf;

static int bbuf_append(ByteBuf *b, const void *src, size_t n) {
    if (b->len + n > b->cap) {
        size_t ncap = b->cap ? b->cap : 8192;
        while (ncap < b->len + n) ncap *= 2;
        uint8_t *nb = (uint8_t *)realloc(b->buf, ncap);
        if (!nb) return -1;
        b->buf = nb;
        b->cap = ncap;
    }
    memcpy(b->buf + b->len, src, n);
    b->len += n;
    return 0;
}

typedef struct {
    uint32_t step_idx;
    uint16_t op_idx;
    uint8_t action;
    uint8_t cause;
    int32_t req_idx;
    int32_t tok_start;
    int32_t tok_end;
    uint32_t n_blocks;
} KvEventHdr;

static int emit_kv(
    ByteBuf *b,
    uint32_t step_idx,
    uint16_t *op_counter,
    uint8_t action,
    uint8_t cause,
    int32_t req_idx,
    int32_t tok_start,
    int32_t tok_end,
    const int32_t *blocks,
    int32_t n_blocks
) {
    KvEventHdr hdr;
    hdr.step_idx = step_idx;
    hdr.op_idx = (*op_counter)++;
    hdr.action = action;
    hdr.cause = cause;
    hdr.req_idx = req_idx;
    hdr.tok_start = tok_start;
    hdr.tok_end = tok_end;
    hdr.n_blocks = (uint32_t)n_blocks;
    if (bbuf_append(b, &hdr, sizeof(hdr)) < 0) return -1;
    if (n_blocks > 0) {
        if (bbuf_append(b, blocks, (size_t)n_blocks * sizeof(int32_t)) < 0) return -1;
    }
    return 0;
}

/* O(1) intrusive doubly-linked deque of block IDs 0..num_kv_blocks-1 */
typedef struct {
    int32_t *prev;
    int32_t *next;
    uint8_t *in_q;
    int32_t head;
    int32_t tail;
    int32_t len;
} BlockDeque;

static inline void bdeq_push_back(BlockDeque *q, int32_t val) {
    q->prev[val] = q->tail;
    q->next[val] = -1;
    q->in_q[val] = 1;
    if (q->tail >= 0) {
        q->next[q->tail] = val;
    } else {
        q->head = val;
    }
    q->tail = val;
    q->len += 1;
}

static inline void bdeq_push_front(BlockDeque *q, int32_t val) {
    q->prev[val] = -1;
    q->next[val] = q->head;
    q->in_q[val] = 1;
    if (q->head >= 0) {
        q->prev[q->head] = val;
    } else {
        q->tail = val;
    }
    q->head = val;
    q->len += 1;
}

static inline int32_t bdeq_pop_front(BlockDeque *q) {
    int32_t val = q->head;
    int32_t nxt = q->next[val];
    q->head = nxt;
    if (nxt >= 0) {
        q->prev[nxt] = -1;
    } else {
        q->tail = -1;
    }
    q->prev[val] = -1;
    q->next[val] = -1;
    q->in_q[val] = 0;
    q->len -= 1;
    return val;
}

static inline void bdeq_remove_value(BlockDeque *q, int32_t val) {
    if (!q->in_q[val]) return;
    int32_t p = q->prev[val];
    int32_t n = q->next[val];
    if (p >= 0) {
        q->next[p] = n;
    } else {
        q->head = n;
    }
    if (n >= 0) {
        q->prev[n] = p;
    } else {
        q->tail = p;
    }
    q->prev[val] = -1;
    q->next[val] = -1;
    q->in_q[val] = 0;
    q->len -= 1;
}

typedef struct {
    int32_t req_idx;
    int32_t computed_before;
    int32_t num_new_tokens;
} Decision;

static Py_ssize_t find_slot_offset(PyTypeObject *tp, const char *name) {
    for (PyMemberDef *m = tp->tp_members; m && m->name; ++m) {
        if (strcmp(m->name, name) == 0) {
            return m->offset;
        }
    }
    return -1;
}

static inline void set_slot_borrowed(PyObject *obj, Py_ssize_t off, PyObject *val) {
    Py_INCREF(val);
    *(PyObject **)((char *)obj + off) = val;
}

static inline int set_slot_int64(PyObject *obj, Py_ssize_t off, int64_t val) {
    if (val >= 0 && val <= INT_CACHE_MAX) {
        PyObject *cached = g_int_cache[val];
        Py_INCREF(cached);
        *(PyObject **)((char *)obj + off) = cached;
        return 0;
    }
    PyObject *py_val = PyLong_FromLongLong((long long)val);
    if (!py_val) return -1;
    *(PyObject **)((char *)obj + off) = py_val;
    return 0;
}

static inline int32_t ceil_div16(int32_t v) {
    return (v + 15) >> 4;
}

static inline int prio_less(int32_t a, int32_t b, const ReqMeta *meta) {
    if (meta[a].prio != meta[b].prio) return meta[a].prio < meta[b].prio;
    if (meta[a].arrived != meta[b].arrived) return meta[a].arrived < meta[b].arrived;
    return meta[a].lex < meta[b].lex;
}

static void heap_push(int32_t *heap, int32_t *hlen, int32_t req, const ReqMeta *meta) {
    int32_t i = (*hlen)++;
    heap[i] = req;
    while (i > 0) {
        int32_t p = (i - 1) >> 1;
        if (!prio_less(heap[i], heap[p], meta)) break;
        int32_t tmp = heap[p];
        heap[p] = heap[i];
        heap[i] = tmp;
        i = p;
    }
}

static int32_t heap_pop(int32_t *heap, int32_t *hlen, const ReqMeta *meta) {
    int32_t top = heap[0];
    int32_t n = --(*hlen);
    if (n > 0) {
        heap[0] = heap[n];
        int32_t i = 0;
        for (;;) {
            int32_t l = (i << 1) + 1;
            int32_t r = l + 1;
            int32_t best = i;
            if (l < n && prio_less(heap[l], heap[best], meta)) best = l;
            if (r < n && prio_less(heap[r], heap[best], meta)) best = r;
            if (best == i) break;
            int32_t tmp = heap[i];
            heap[i] = heap[best];
            heap[best] = tmp;
            i = best;
        }
    }
    return top;
}

static void sort_by_lex(int32_t *arr, int32_t n, const ReqMeta *meta) {
    for (int32_t i = 1; i < n; ++i) {
        int32_t key = arr[i];
        int32_t kl = meta[key].lex;
        int32_t j = i - 1;
        while (j >= 0 && meta[arr[j]].lex > kl) {
            arr[j + 1] = arr[j];
            --j;
        }
        arr[j + 1] = key;
    }
}

static inline int extract_res_attr_int64(
    PyObject *res,
    PyObject *res_dict,
    PyObject *attr_name,
    int64_t *out
) {
    if (res_dict && PyDict_CheckExact(res_dict)) {
        PyObject *borrowed = PyDict_GetItemWithError(res_dict, attr_name);
        if (borrowed) {
            *out = PyLong_AsLongLong(borrowed);
            return PyErr_Occurred() ? -1 : 0;
        }
        if (PyErr_Occurred()) return -1;
    }
    PyObject *owned = PyObject_GetAttr(res, attr_name);
    if (!owned) return -1;
    *out = PyLong_AsLongLong(owned);
    Py_DECREF(owned);
    return PyErr_Occurred() ? -1 : 0;
}

static int sync_clock_now(PyObject *clock_obj, int64_t now_ps) {
    PyObject *py_now = (now_ps >= 0 && now_ps <= INT_CACHE_MAX)
        ? g_int_cache[now_ps]
        : PyLong_FromLongLong((long long)now_ps);
    if (!py_now) return -1;
    int rc = PyObject_SetAttr(clock_obj, g_str_priv_now_ps, py_now);
    if (!(now_ps >= 0 && now_ps <= INT_CACHE_MAX)) {
        Py_DECREF(py_now);
    }
    return rc;
}

static PyObject *run_surrogate_loop(PyObject *self, PyObject *args) {
    (void)self;
    PyTypeObject *sr_type = NULL;
    PyTypeObject *rec_type = NULL;
    PyTypeObject *res_type = NULL;
    PyTypeObject *srr_type = NULL;
    PyObject *prefill_phase = NULL;
    PyObject *decode_phase = NULL;
    PyObject *sink_fn = NULL;
    int is_obs_sink = 0;
    PyObject *clock_obj = NULL;
    int sync_clock_each_step = 0;

    int budget = 0;
    int max_num_seqs = 0;
    int enable_chunked = 0;
    int long_threshold = 0;
    int max_model_len = 0;
    int is_priority = 0;
    int num_kv_blocks = 0;
    int full_isl = 0;
    int watermark_blocks = 0;
    int enable_prefix_caching = 0;
    long long initial_now_ps = 0;

    PyObject *req_id_objs = NULL;
    PyObject *full_outputs_list = NULL;
    Py_buffer meta_view = {NULL, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL};
    Py_buffer hash_view = {NULL, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL};
    int num_unique_hashes = 0;

    if (!PyArg_ParseTuple(
            args,
            "O!O!O!O!OOOiOi"
            "iiiiiiiiiiL"
            "OOy*y*i",
            &PyType_Type, &sr_type,
            &PyType_Type, &rec_type,
            &PyType_Type, &res_type,
            &PyType_Type, &srr_type,
            &prefill_phase,
            &decode_phase,
            &sink_fn,
            &is_obs_sink,
            &clock_obj,
            &sync_clock_each_step,
            &budget,
            &max_num_seqs,
            &enable_chunked,
            &long_threshold,
            &max_model_len,
            &is_priority,
            &num_kv_blocks,
            &full_isl,
            &watermark_blocks,
            &enable_prefix_caching,
            &initial_now_ps,
            &req_id_objs,
            &full_outputs_list,
            &meta_view,
            &hash_view,
            &num_unique_hashes)) {
        return NULL;
    }

    Py_ssize_t sr_rid = find_slot_offset(sr_type, "request_id");
    Py_ssize_t sr_ph  = find_slot_offset(sr_type, "phase");
    Py_ssize_t sr_new = find_slot_offset(sr_type, "num_new_tokens");
    Py_ssize_t sr_cac = find_slot_offset(sr_type, "num_cached_tokens");
    Py_ssize_t sr_ctx = find_slot_offset(sr_type, "context_length");

    Py_ssize_t rc_idx = find_slot_offset(rec_type, "step_index");
    Py_ssize_t rc_vt  = find_slot_offset(rec_type, "virtual_time_ps");
    Py_ssize_t rc_sch = find_slot_offset(rec_type, "scheduled");
    Py_ssize_t rc_pre = find_slot_offset(rec_type, "preempted_request_ids");
    Py_ssize_t rc_fin = find_slot_offset(rec_type, "finished_request_ids");
    Py_ssize_t rc_ns  = find_slot_offset(rec_type, "num_sampled");
    Py_ssize_t rc_pad = find_slot_offset(rec_type, "num_tokens_after_padding");
    Py_ssize_t rc_smp = find_slot_offset(rec_type, "sampled_request_ids");
    Py_ssize_t rc_col = find_slot_offset(rec_type, "collective_service");

    Py_ssize_t srr_rid = find_slot_offset(srr_type, "request_id");
    Py_ssize_t srr_arr = find_slot_offset(srr_type, "arrived_at_ps");
    Py_ssize_t srr_fst = find_slot_offset(srr_type, "first_released_at_ps");
    Py_ssize_t srr_cmp = find_slot_offset(srr_type, "completed_at_ps");
    Py_ssize_t srr_out = find_slot_offset(srr_type, "output_token_ids");
    Py_ssize_t srr_pre = find_slot_offset(srr_type, "num_preemptions");

    if (sr_rid < 0 || sr_ph < 0 || sr_new < 0 || sr_cac < 0 || sr_ctx < 0 ||
        rc_idx < 0 || rc_vt < 0 || rc_sch < 0 || rc_pre < 0 || rc_fin < 0 ||
        rc_ns < 0 || rc_pad < 0 || rc_smp < 0 || rc_col < 0 ||
        srr_rid < 0 || srr_arr < 0 || srr_fst < 0 || srr_cmp < 0 || srr_out < 0 || srr_pre < 0) {
        PyBuffer_Release(&meta_view);
        PyBuffer_Release(&hash_view);
        PyErr_SetString(PyExc_RuntimeError, "missing slot offsets on surrogate dataclasses");
        return NULL;
    }

    int32_t n_reqs = (int32_t)PyList_GET_SIZE(req_id_objs);
    if ((size_t)meta_view.len != (size_t)n_reqs * sizeof(ReqMeta)) {
        PyBuffer_Release(&meta_view);
        PyBuffer_Release(&hash_view);
        PyErr_SetString(PyExc_ValueError, "request metadata buffer size mismatch");
        return NULL;
    }
    const ReqMeta *meta = (const ReqMeta *)meta_view.buf;
    const int32_t *flat_hashes = (const int32_t *)hash_view.buf;

    uint8_t *req_status = (uint8_t *)calloc((size_t)n_reqs, sizeof(uint8_t));
    int32_t *req_computed = (int32_t *)calloc((size_t)n_reqs, sizeof(int32_t));
    int32_t *req_emitted = (int32_t *)calloc((size_t)n_reqs, sizeof(int32_t));
    int32_t *req_cached = (int32_t *)calloc((size_t)n_reqs, sizeof(int32_t));
    uint8_t *req_cached_rep = (uint8_t *)calloc((size_t)n_reqs, sizeof(uint8_t));
    int32_t *req_preemptions = (int32_t *)calloc((size_t)n_reqs, sizeof(int32_t));
    int64_t *req_first_rel = (int64_t *)calloc((size_t)n_reqs, sizeof(int64_t));
    uint8_t *req_has_first_rel = (uint8_t *)calloc((size_t)n_reqs, sizeof(uint8_t));
    int64_t *req_completed = (int64_t *)calloc((size_t)n_reqs, sizeof(int64_t));
    IntVec *req_blocks = (IntVec *)calloc((size_t)n_reqs, sizeof(IntVec));

    int32_t *admitted_idx = (int32_t *)calloc((size_t)n_reqs, sizeof(int32_t));
    int64_t *admitted_ts = (int64_t *)calloc((size_t)n_reqs, sizeof(int64_t));
    int32_t *finished_order = (int32_t *)calloc((size_t)n_reqs, sizeof(int32_t));

    int32_t wait_cap = n_reqs * 2 + 8;
    int32_t *wait_ring = (int32_t *)calloc((size_t)wait_cap, sizeof(int32_t));
    int32_t *running = (int32_t *)calloc((size_t)n_reqs + 4, sizeof(int32_t));
    Decision *decisions = (Decision *)calloc((size_t)n_reqs + 4, sizeof(Decision));
    int32_t *preempted_step = (int32_t *)calloc((size_t)n_reqs + 4, sizeof(int32_t));
    int32_t *pending_fin = (int32_t *)calloc((size_t)n_reqs + 4, sizeof(int32_t));
    int32_t *next_fin = (int32_t *)calloc((size_t)n_reqs + 4, sizeof(int32_t));
    uint8_t *is_sampled = (uint8_t *)calloc((size_t)n_reqs, sizeof(uint8_t));

    int32_t *blk_ref = (int32_t *)calloc((size_t)num_kv_blocks, sizeof(int32_t));
    int32_t *blk_hash = (int32_t *)calloc((size_t)num_kv_blocks, sizeof(int32_t));
    int32_t *bdeq_prev = (int32_t *)malloc((size_t)num_kv_blocks * sizeof(int32_t));
    int32_t *bdeq_next = (int32_t *)malloc((size_t)num_kv_blocks * sizeof(int32_t));
    uint8_t *bdeq_inq = (uint8_t *)calloc((size_t)num_kv_blocks, sizeof(uint8_t));
    IntVec *prefix_lists = enable_prefix_caching
        ? (IntVec *)calloc((size_t)(num_unique_hashes + 2), sizeof(IntVec))
        : NULL;
    int32_t *tmp_blocks1 = (int32_t *)malloc(((size_t)num_kv_blocks + 4) * sizeof(int32_t));
    int32_t *tmp_blocks2 = (int32_t *)malloc(((size_t)num_kv_blocks + 4) * sizeof(int32_t));
    int32_t *tmp_blocks3 = (int32_t *)malloc(((size_t)num_kv_blocks + 4) * sizeof(int32_t));
    int32_t *tmp_ordered = (int32_t *)malloc(((size_t)num_kv_blocks + 4) * sizeof(int32_t));

    ByteBuf kv_buf = {NULL, 0, 0};
    PyObject *records_out = NULL;
    PyObject *results_out = NULL;
    PyObject *ret_tuple = NULL;
    int64_t now_ps = initial_now_ps;

    if (!req_status || !req_computed || !req_emitted || !req_cached || !req_cached_rep ||
        !req_preemptions || !req_first_rel || !req_has_first_rel || !req_completed ||
        !req_blocks || !admitted_idx || !admitted_ts || !finished_order ||
        !wait_ring || !running || !decisions || !preempted_step || !pending_fin ||
        !next_fin || !is_sampled || !blk_ref || !blk_hash || !bdeq_prev || !bdeq_next ||
        !bdeq_inq || (enable_prefix_caching && !prefix_lists) ||
        !tmp_blocks1 || !tmp_blocks2 || !tmp_blocks3 || !tmp_ordered) {
        PyErr_NoMemory();
        goto cleanup;
    }

    BlockDeque free_q = {bdeq_prev, bdeq_next, bdeq_inq, -1, -1, 0};
    bdeq_prev[0] = -1;
    bdeq_next[0] = -1;
    for (int32_t b = 1; b < num_kv_blocks; ++b) {
        bdeq_push_back(&free_q, b);
    }

    records_out = PyList_New(0);
    results_out = PyList_New(0);
    if (!records_out || !results_out) goto cleanup;

    int32_t gate_cursor = 0;
    int32_t admitted_len = 0;
    int32_t finished_total = 0;

    int32_t wait_head = 0;
    int32_t wait_len = 0;
    int32_t running_len = 0;
    int32_t pending_fin_len = 0;
    uint32_t step_index = 0;

    while ((gate_cursor < n_reqs) || (wait_len > 0) || (running_len > 0) || (pending_fin_len > 0)) {
        /* 1. _admit_or_advance (DEPLOY-19 inter-arrival gap advancement) */
        while (!(wait_len > 0 || running_len > 0)) {
            while (gate_cursor < n_reqs) {
                int32_t r = meta[gate_cursor].gate_order;
                if (meta[r].arrived > now_ps) break;
                gate_cursor += 1;
                req_status[r] = REQ_WAITING;
                if (is_priority) {
                    heap_push(wait_ring, &wait_len, r, meta);
                } else {
                    int32_t pos = (wait_head + wait_len) % wait_cap;
                    wait_ring[pos] = r;
                    wait_len += 1;
                }
                admitted_idx[admitted_len] = r;
                admitted_ts[admitted_len] = now_ps;
                admitted_len += 1;
            }
            if (wait_len > 0) break;
            if (gate_cursor >= n_reqs) break;
            int64_t next_ts = meta[meta[gate_cursor].gate_order].arrived;
            if (next_ts > now_ps) now_ps = next_ts;
        }
        if (wait_len > 0 || running_len > 0) {
            while (gate_cursor < n_reqs) {
                int32_t r = meta[gate_cursor].gate_order;
                if (meta[r].arrived > now_ps) break;
                gate_cursor += 1;
                req_status[r] = REQ_WAITING;
                if (is_priority) {
                    heap_push(wait_ring, &wait_len, r, meta);
                } else {
                    int32_t pos = (wait_head + wait_len) % wait_cap;
                    wait_ring[pos] = r;
                    wait_len += 1;
                }
                admitted_idx[admitted_len] = r;
                admitted_ts[admitted_len] = now_ps;
                admitted_len += 1;
            }
        }

        uint16_t op_counter = 0;
        int32_t dec_len = 0;
        int32_t pre_len = 0;
        int32_t tok_budget = budget;

        /* 2a. _schedule_running */
        int32_t r_idx = 0;
        while (r_idx < running_len && tok_budget > 0) {
            int32_t r = running[r_idx];
            int32_t num_tok = meta[r].prompt_len + req_emitted[r];
            int32_t nnew = num_tok - req_computed[r];
            if (long_threshold > 0 && long_threshold < nnew) nnew = long_threshold;
            if (nnew > tok_budget) nnew = tok_budget;
            int32_t mcap = max_model_len - req_computed[r] - 1;
            if (nnew > mcap) nnew = mcap;
            if (nnew <= 0) {
                r_idx += 1;
                continue;
            }
            int32_t target = req_computed[r] + nnew;

            int can_alloc = 0;
            for (;;) {
                int32_t held = req_blocks[r].len;
                int32_t req_new = ceil_div16(target) - held;
                if (req_new < 0) req_new = 0;
                if (req_new <= free_q.len) {
                    can_alloc = 1;
                    break;
                }
                int32_t v_pos = running_len - 1;
                if (is_priority) {
                    v_pos = 0;
                    for (int32_t j = 1; j < running_len; ++j) {
                        int32_t cand = running[j];
                        int32_t best = running[v_pos];
                        if (meta[cand].prio > meta[best].prio ||
                            (meta[cand].prio == meta[best].prio &&
                             meta[cand].arrived > meta[best].arrived)) {
                            v_pos = j;
                        }
                    }
                }
                int32_t victim = running[v_pos];
                memmove(running + v_pos, running + v_pos + 1, (size_t)(running_len - v_pos - 1) * sizeof(int32_t));
                running_len -= 1;

                for (int32_t d = 0; d < dec_len; ++d) {
                    if (decisions[d].req_idx == victim) {
                        tok_budget += decisions[d].num_new_tokens;
                        memmove(decisions + d, decisions + d + 1, (size_t)(dec_len - d - 1) * sizeof(Decision));
                        dec_len -= 1;
                        r_idx -= 1;
                        break;
                    }
                }

                int32_t v_comp = req_computed[victim];
                if (req_blocks[victim].len > 0) {
                    int32_t nb = req_blocks[victim].len;
                    for (int32_t bi = 0; bi < nb; ++bi) {
                        tmp_ordered[bi] = req_blocks[victim].data[nb - 1 - bi];
                    }
                    if (emit_kv(&kv_buf, step_index, &op_counter, KV_RELEASE, CAUSE_SCHEDULER_RECOMPUTE,
                                victim, 0, nb * 16, tmp_ordered, nb) < 0) {
                        PyErr_NoMemory();
                        goto cleanup;
                    }
                    int32_t n_prep = 0, n_app = 0, n_free = 0;
                    for (int32_t bi = 0; bi < nb; ++bi) {
                        int32_t bid = tmp_ordered[bi];
                        blk_ref[bid] -= 1;
                        if (blk_ref[bid] == 0) {
                            if (blk_hash[bid] == 0) tmp_blocks3[n_free++] = bid;
                            if (blk_hash[bid] == 0 && enable_prefix_caching) {
                                tmp_blocks1[n_prep++] = bid;
                            } else {
                                tmp_blocks2[n_app++] = bid;
                            }
                        }
                    }
                    for (int32_t pi = n_prep - 1; pi >= 0; --pi) bdeq_push_front(&free_q, tmp_blocks1[pi]);
                    for (int32_t ai = 0; ai < n_app; ++ai) bdeq_push_back(&free_q, tmp_blocks2[ai]);
                    if (n_free > 0) {
                        if (emit_kv(&kv_buf, step_index, &op_counter, KV_FREE, CAUSE_SCHEDULER_RECOMPUTE,
                                    victim, 0, n_free * 16, tmp_blocks3, n_free) < 0) {
                            PyErr_NoMemory();
                            goto cleanup;
                        }
                    }
                    req_blocks[victim].len = 0;
                }
                if (v_comp > 0) {
                    if (emit_kv(&kv_buf, step_index, &op_counter, KV_RECOMPUTE, CAUSE_SCHEDULER_RECOMPUTE,
                                victim, 0, v_comp, NULL, 0) < 0) {
                        PyErr_NoMemory();
                        goto cleanup;
                    }
                }
                req_computed[victim] = 0;
                req_cached[victim] = 0;
                req_preemptions[victim] += 1;
                req_status[victim] = REQ_PREEMPTED;
                if (is_priority) {
                    heap_push(wait_ring, &wait_len, victim, meta);
                } else {
                    wait_head = (wait_head - 1 + wait_cap) % wait_cap;
                    wait_ring[wait_head] = victim;
                    wait_len += 1;
                }
                preempted_step[pre_len++] = victim;
                if (victim == r) break;
            }
            if (!can_alloc) break;

            int32_t held = req_blocks[r].len;
            int32_t new_cnt = ceil_div16(target) - held;
            if (new_cnt < 0) new_cnt = 0;
            int32_t cap_start = held * 16;
            int32_t cap_end = cap_start + new_cnt * 16;
            if (new_cnt > 0) {
                if (emit_kv(&kv_buf, step_index, &op_counter, KV_RESERVE, CAUSE_NONE,
                            r, cap_start, cap_end, NULL, 0) < 0) {
                    PyErr_NoMemory();
                    goto cleanup;
                }
                for (int32_t ni = 0; ni < new_cnt; ++ni) {
                    int32_t bid = bdeq_pop_front(&free_q);
                    if (blk_hash[bid] != 0) {
                        if (emit_kv(&kv_buf, step_index, &op_counter, KV_EVICT, CAUSE_PREFIX_CAPACITY,
                                    -1, 0, 16, &bid, 1) < 0) {
                            PyErr_NoMemory();
                            goto cleanup;
                        }
                        ivec_remove_one(&prefix_lists[blk_hash[bid]], bid);
                        blk_hash[bid] = 0;
                    }
                    blk_ref[bid] += 1;
                    tmp_blocks1[ni] = bid;
                }
                if (ivec_extend(&req_blocks[r], tmp_blocks1, new_cnt) < 0) {
                    PyErr_NoMemory();
                    goto cleanup;
                }
                if (emit_kv(&kv_buf, step_index, &op_counter, KV_ALLOCATE, CAUSE_NONE,
                            r, cap_start, cap_end, tmp_blocks1, new_cnt) < 0) {
                    PyErr_NoMemory();
                    goto cleanup;
                }
            }
            if (enable_prefix_caching) {
                int32_t full_blks = target >> 4;
                const int32_t *rh = flat_hashes + meta[r].hash_off;
                for (int32_t bi = 0; bi < full_blks; ++bi) {
                    int32_t bid = req_blocks[r].data[bi];
                    int32_t hid = rh[bi];
                    if (blk_hash[bid] == 0) {
                        blk_hash[bid] = hid;
                        if (ivec_push(&prefix_lists[hid], bid) < 0) {
                            PyErr_NoMemory();
                            goto cleanup;
                        }
                    } else if (blk_hash[bid] != hid) {
                        PyErr_SetString(
                            PyExc_RuntimeError,
                            "request block hash changed while still referenced"
                        );
                        goto cleanup;
                    }
                }
            }
            int32_t w_start = req_computed[r];
            if (target > w_start) {
                if (emit_kv(&kv_buf, step_index, &op_counter, KV_WRITE, CAUSE_NONE,
                            r, w_start, target, req_blocks[r].data, req_blocks[r].len) < 0) {
                    PyErr_NoMemory();
                    goto cleanup;
                }
            }
            decisions[dec_len].req_idx = r;
            decisions[dec_len].computed_before = req_computed[r];
            decisions[dec_len].num_new_tokens = nnew;
            dec_len += 1;
            tok_budget -= nnew;
            r_idx += 1;
        }

        /* 2b. _schedule_waiting (only if pre_len == 0) */
        if (pre_len == 0) {
            while (wait_len > 0 && tok_budget > 0) {
                if (running_len >= max_num_seqs) break;
                int32_t r = is_priority ? wait_ring[0] : wait_ring[wait_head];
                int32_t num_tok = meta[r].prompt_len + req_emitted[r];

                int32_t n_hits = 0;
                if (enable_prefix_caching) {
                    int32_t max_hit_blks = (num_tok - 1) >> 4;
                    if (max_hit_blks > meta[r].hash_len) max_hit_blks = meta[r].hash_len;
                    const int32_t *rh = flat_hashes + meta[r].hash_off;
                    for (int32_t bi = 0; bi < max_hit_blks; ++bi) {
                        int32_t hid = rh[bi];
                        IntVec *plist = &prefix_lists[hid];
                        int32_t found = -1;
                        for (int32_t ci = 0; ci < plist->len; ++ci) {
                            int32_t cand = plist->data[ci];
                            if (blk_hash[cand] == hid) {
                                found = cand;
                                break;
                            }
                        }
                        if (found < 0) break;
                        tmp_ordered[n_hits++] = found;
                    }
                }
                int32_t prefix_tokens = n_hits * 16;

                int32_t nnew = num_tok - prefix_tokens;
                if (long_threshold > 0 && long_threshold < nnew) nnew = long_threshold;
                if (!enable_chunked && nnew > tok_budget) break;
                if (nnew > tok_budget) nnew = tok_budget;
                if (nnew <= 0) {
                    PyErr_SetString(PyExc_RuntimeError, "waiting request has no schedulable tokens");
                    goto cleanup;
                }
                int32_t target = prefix_tokens + nnew;

                int32_t held = req_blocks[r].len + n_hits;
                int32_t reclaimable = 0;
                for (int32_t hi = 0; hi < n_hits; ++hi) {
                    if (blk_ref[tmp_ordered[hi]] == 0) reclaimable += 1;
                }
                int32_t wm = (running_len > 0 &&
                              (req_status[r] == REQ_WAITING || req_status[r] == REQ_PREEMPTED))
                             ? watermark_blocks : 0;
                if (full_isl) {
                    int32_t full_tok = num_tok < max_model_len ? num_tok : max_model_len;
                    int32_t fn = ceil_div16(full_tok) - held;
                    if (fn < 0) fn = 0;
                    if (fn + reclaimable + wm > free_q.len) break;
                }
                int32_t req_new = ceil_div16(target) - held;
                if (req_new < 0) req_new = 0;
                if (req_new + reclaimable + wm > free_q.len) break;

                if (is_priority) {
                    (void)heap_pop(wait_ring, &wait_len, meta);
                } else {
                    wait_head = (wait_head + 1) % wait_cap;
                    wait_len -= 1;
                }

                if (n_hits > 0) {
                    if (emit_kv(&kv_buf, step_index, &op_counter, KV_BIND_PREFIX, CAUSE_NONE,
                                r, 0, prefix_tokens, tmp_ordered, n_hits) < 0) {
                        PyErr_NoMemory();
                        goto cleanup;
                    }
                }
                int32_t cap_start = held * 16;
                int32_t cap_end = cap_start + req_new * 16;
                if (req_new > 0) {
                    if (emit_kv(&kv_buf, step_index, &op_counter, KV_RESERVE, CAUSE_NONE,
                                r, cap_start, cap_end, NULL, 0) < 0) {
                        PyErr_NoMemory();
                        goto cleanup;
                    }
                }
                int32_t n_touch = 0, n_retain = 0;
                for (int32_t hi = 0; hi < n_hits; ++hi) {
                    int32_t bid = tmp_ordered[hi];
                    if (blk_ref[bid] == 0) {
                        bdeq_remove_value(&free_q, bid);
                        tmp_blocks1[n_touch++] = bid;
                    } else {
                        tmp_blocks2[n_retain++] = bid;
                    }
                    blk_ref[bid] += 1;
                }
                if (n_touch > 0) {
                    if (emit_kv(&kv_buf, step_index, &op_counter, KV_TOUCH, CAUSE_NONE,
                                r, 0, n_touch * 16, tmp_blocks1, n_touch) < 0) {
                        PyErr_NoMemory();
                        goto cleanup;
                    }
                }
                if (n_retain > 0) {
                    if (emit_kv(&kv_buf, step_index, &op_counter, KV_RETAIN, CAUSE_NONE,
                                r, 0, n_retain * 16, tmp_blocks2, n_retain) < 0) {
                        PyErr_NoMemory();
                        goto cleanup;
                    }
                }
                if (n_hits > 0) {
                    if (ivec_extend(&req_blocks[r], tmp_ordered, n_hits) < 0) {
                        PyErr_NoMemory();
                        goto cleanup;
                    }
                }
                if (req_new > 0) {
                    for (int32_t ni = 0; ni < req_new; ++ni) {
                        int32_t bid = bdeq_pop_front(&free_q);
                        if (blk_hash[bid] != 0) {
                            if (emit_kv(&kv_buf, step_index, &op_counter, KV_EVICT, CAUSE_PREFIX_CAPACITY,
                                        -1, 0, 16, &bid, 1) < 0) {
                                PyErr_NoMemory();
                                goto cleanup;
                            }
                            ivec_remove_one(&prefix_lists[blk_hash[bid]], bid);
                            blk_hash[bid] = 0;
                        }
                        blk_ref[bid] += 1;
                        tmp_blocks1[ni] = bid;
                    }
                    if (ivec_extend(&req_blocks[r], tmp_blocks1, req_new) < 0) {
                        PyErr_NoMemory();
                        goto cleanup;
                    }
                    if (emit_kv(&kv_buf, step_index, &op_counter, KV_ALLOCATE, CAUSE_NONE,
                                r, cap_start, cap_end, tmp_blocks1, req_new) < 0) {
                        PyErr_NoMemory();
                        goto cleanup;
                    }
                }
                if (enable_prefix_caching) {
                    int32_t full_blks = target >> 4;
                    const int32_t *rh = flat_hashes + meta[r].hash_off;
                    for (int32_t bi = 0; bi < full_blks; ++bi) {
                        int32_t bid = req_blocks[r].data[bi];
                        int32_t hid = rh[bi];
                        if (blk_hash[bid] == 0) {
                            blk_hash[bid] = hid;
                            if (ivec_push(&prefix_lists[hid], bid) < 0) {
                                PyErr_NoMemory();
                                goto cleanup;
                            }
                        } else if (blk_hash[bid] != hid) {
                            PyErr_SetString(
                                PyExc_RuntimeError,
                                "request block hash changed while still referenced"
                            );
                            goto cleanup;
                        }
                    }
                }
                int32_t w_start = n_hits > 0 ? prefix_tokens : req_computed[r];
                if (target > w_start) {
                    if (emit_kv(&kv_buf, step_index, &op_counter, KV_WRITE, CAUSE_NONE,
                                r, w_start, target, req_blocks[r].data, req_blocks[r].len) < 0) {
                        PyErr_NoMemory();
                        goto cleanup;
                    }
                }

                req_computed[r] = prefix_tokens;
                req_cached[r] = prefix_tokens;
                req_status[r] = REQ_RUNNING;
                running[running_len++] = r;
                decisions[dec_len].req_idx = r;
                decisions[dec_len].computed_before = prefix_tokens;
                decisions[dec_len].num_new_tokens = nnew;
                dec_len += 1;
                tok_budget -= nnew;
            }
        }

        if (dec_len == 0 && pre_len == 0 && pending_fin_len == 0) {
            (void)sync_clock_now(clock_obj, now_ps);
            PyErr_SetString(
                PyExc_RuntimeError,
                "surrogate scheduler made no progress; the waiting head cannot be admitted"
            );
            goto cleanup;
        }

        /* 3. Construct StepRecord */
        PyObject *sched_list = PyList_New(dec_len);
        PyObject *samp_list = PyList_New(0);
        if (!sched_list || !samp_list) {
            Py_XDECREF(sched_list);
            Py_XDECREF(samp_list);
            goto cleanup;
        }
        int32_t n_sampled = 0;
        for (int32_t d = 0; d < dec_len; ++d) {
            int32_t r = decisions[d].req_idx;
            int32_t cb = decisions[d].computed_before;
            int32_t nn = decisions[d].num_new_tokens;
            int32_t ctx = cb + nn;
            PyObject *ph = (cb < meta[r].prompt_len) ? prefill_phase : decode_phase;
            int32_t cac = req_cached_rep[r] ? 0 : req_cached[r];
            req_cached_rep[r] = 1;

            PyObject *sr = sr_type->tp_alloc(sr_type, 0);
            if (!sr) {
                Py_DECREF(sched_list);
                Py_DECREF(samp_list);
                goto cleanup;
            }
            PyObject *rid = PyList_GET_ITEM(req_id_objs, r);
            set_slot_borrowed(sr, sr_rid, rid);
            set_slot_borrowed(sr, sr_ph, ph);
            if (set_slot_int64(sr, sr_new, nn) < 0 ||
                set_slot_int64(sr, sr_cac, cac) < 0 ||
                set_slot_int64(sr, sr_ctx, ctx) < 0) {
                Py_DECREF(sr);
                Py_DECREF(sched_list);
                Py_DECREF(samp_list);
                goto cleanup;
            }
            PyList_SET_ITEM(sched_list, d, sr);

            if (ctx >= meta[r].prompt_len) {
                is_sampled[r] = 1;
                n_sampled += 1;
                if (PyList_Append(samp_list, rid) < 0) {
                    Py_DECREF(sched_list);
                    Py_DECREF(samp_list);
                    goto cleanup;
                }
            } else {
                is_sampled[r] = 0;
            }
            if (!req_has_first_rel[r]) {
                req_has_first_rel[r] = 1;
                req_first_rel[r] = now_ps;
            }
        }

        if (pre_len > 1) sort_by_lex(preempted_step, pre_len, meta);
        PyObject *pre_py = PyList_New(pre_len);
        if (!pre_py) {
            Py_DECREF(sched_list);
            Py_DECREF(samp_list);
            goto cleanup;
        }
        for (int32_t pi = 0; pi < pre_len; ++pi) {
            PyObject *rid = PyList_GET_ITEM(req_id_objs, preempted_step[pi]);
            Py_INCREF(rid);
            PyList_SET_ITEM(pre_py, pi, rid);
        }

        if (pending_fin_len > 1) sort_by_lex(pending_fin, pending_fin_len, meta);
        PyObject *fin_py = PyList_New(pending_fin_len);
        if (!fin_py) {
            Py_DECREF(sched_list);
            Py_DECREF(samp_list);
            Py_DECREF(pre_py);
            goto cleanup;
        }
        for (int32_t fi = 0; fi < pending_fin_len; ++fi) {
            PyObject *rid = PyList_GET_ITEM(req_id_objs, pending_fin[fi]);
            Py_INCREF(rid);
            PyList_SET_ITEM(fin_py, fi, rid);
        }
        pending_fin_len = 0;

        PyObject *rec = rec_type->tp_alloc(rec_type, 0);
        if (!rec) {
            Py_DECREF(sched_list);
            Py_DECREF(samp_list);
            Py_DECREF(pre_py);
            Py_DECREF(fin_py);
            goto cleanup;
        }
        *(PyObject **)((char *)rec + rc_sch) = sched_list;
        *(PyObject **)((char *)rec + rc_pre) = pre_py;
        *(PyObject **)((char *)rec + rc_fin) = fin_py;
        *(PyObject **)((char *)rec + rc_smp) = samp_list;
        set_slot_borrowed(rec, rc_pad, Py_None);
        set_slot_borrowed(rec, rc_col, Py_None);
        if (set_slot_int64(rec, rc_idx, (int64_t)step_index) < 0 ||
            set_slot_int64(rec, rc_vt, now_ps) < 0 ||
            set_slot_int64(rec, rc_ns, n_sampled) < 0) {
            Py_DECREF(rec);
            goto cleanup;
        }

        if (sync_clock_each_step) {
            PyObject *vt_py = *(PyObject **)((char *)rec + rc_vt);
            if (PyObject_SetAttr(clock_obj, g_str_priv_now_ps, vt_py) < 0) {
                Py_DECREF(rec);
                goto cleanup;
            }
        }

        /* 4. _price */
        PyObject *res = is_obs_sink
            ? PyObject_CallFunctionObjArgs(sink_fn, rec, Py_None, NULL)
            : PyObject_CallOneArg(sink_fn, rec);
        if (!res) {
            (void)sync_clock_now(clock_obj, now_ps);
            Py_DECREF(rec);
            goto cleanup;
        }
        if (res == Py_None) {
            (void)sync_clock_now(clock_obj, now_ps);
            Py_DECREF(res);
            Py_DECREF(rec);
            PyErr_SetString(PyExc_RuntimeError, "surrogate step sink returned no priced StepResult");
            goto cleanup;
        }
        if (!PyObject_TypeCheck(res, res_type)) {
            (void)sync_clock_now(clock_obj, now_ps);
            Py_DECREF(res);
            Py_DECREF(rec);
            PyErr_SetString(PyExc_TypeError, "surrogate step sink must return a StepResult");
            goto cleanup;
        }

        PyObject **dict_ptr = _PyObject_GetDictPtr(res);
        PyObject *res_dict = dict_ptr ? *dict_ptr : NULL;
        int64_t res_idx = 0, res_lat = 0, res_cmp = 0;
        if (extract_res_attr_int64(res, res_dict, g_str_step_index, &res_idx) < 0 ||
            extract_res_attr_int64(res, res_dict, g_str_step_lat, &res_lat) < 0 ||
            extract_res_attr_int64(res, res_dict, g_str_comp_at, &res_cmp) < 0) {
            (void)sync_clock_now(clock_obj, now_ps);
            Py_DECREF(res);
            Py_DECREF(rec);
            goto cleanup;
        }
        if ((uint32_t)res_idx != step_index) {
            (void)sync_clock_now(clock_obj, now_ps);
            Py_DECREF(res);
            Py_DECREF(rec);
            PyErr_SetString(PyExc_ValueError, "priced StepResult belongs to another step");
            goto cleanup;
        }
        if (res_cmp != now_ps + res_lat) {
            (void)sync_clock_now(clock_obj, now_ps);
            Py_DECREF(res);
            Py_DECREF(rec);
            PyErr_SetString(PyExc_ValueError, "priced StepResult does not conserve release plus latency");
            goto cleanup;
        }

        if (sync_clock_each_step) {
            PyObject *clk_now_obj = PyObject_GetAttr(clock_obj, g_str_priv_now_ps);
            if (!clk_now_obj) {
                Py_DECREF(res);
                Py_DECREF(rec);
                goto cleanup;
            }
            int64_t clk_now = PyLong_AsLongLong(clk_now_obj);
            Py_DECREF(clk_now_obj);
            if (PyErr_Occurred()) {
                Py_DECREF(res);
                Py_DECREF(rec);
                goto cleanup;
            }
            if (res_cmp > clk_now) {
                now_ps = res_cmp;
                if (sync_clock_now(clock_obj, now_ps) < 0) {
                    Py_DECREF(res);
                    Py_DECREF(rec);
                    goto cleanup;
                }
            } else {
                now_ps = clk_now;
            }
        } else {
            if (res_cmp > now_ps) now_ps = res_cmp;
        }

        /* 5. _settle */
        int32_t n_fin_now = 0;
        for (int32_t d = 0; d < dec_len; ++d) {
            int32_t r = decisions[d].req_idx;
            req_computed[r] += decisions[d].num_new_tokens;
            if (!is_sampled[r]) continue;
            is_sampled[r] = 0;
            req_emitted[r] += 1;
            if (req_emitted[r] >= meta[r].out_cap ||
                (meta[r].prompt_len + req_emitted[r]) >= max_model_len) {
                next_fin[n_fin_now++] = r;
            }
        }
        for (int32_t fi = 0; fi < n_fin_now; ++fi) {
            int32_t r = next_fin[fi];
            for (int32_t rj = 0; rj < running_len; ++rj) {
                if (running[rj] == r) {
                    memmove(running + rj, running + rj + 1, (size_t)(running_len - rj - 1) * sizeof(int32_t));
                    running_len -= 1;
                    break;
                }
            }
            if (req_blocks[r].len > 0) {
                int32_t nb = req_blocks[r].len;
                for (int32_t bi = 0; bi < nb; ++bi) {
                    tmp_ordered[bi] = req_blocks[r].data[nb - 1 - bi];
                }
                if (emit_kv(&kv_buf, step_index, &op_counter, KV_RELEASE, CAUSE_REQUEST_RELEASE,
                            r, 0, nb * 16, tmp_ordered, nb) < 0) {
                    Py_DECREF(res);
                    Py_DECREF(rec);
                    PyErr_NoMemory();
                    goto cleanup;
                }
                int32_t n_prep = 0, n_app = 0, n_free = 0;
                for (int32_t bi = 0; bi < nb; ++bi) {
                    int32_t bid = tmp_ordered[bi];
                    blk_ref[bid] -= 1;
                    if (blk_ref[bid] == 0) {
                        if (blk_hash[bid] == 0) tmp_blocks3[n_free++] = bid;
                        if (blk_hash[bid] == 0 && enable_prefix_caching) {
                            tmp_blocks1[n_prep++] = bid;
                        } else {
                            tmp_blocks2[n_app++] = bid;
                        }
                    }
                }
                for (int32_t pi = n_prep - 1; pi >= 0; --pi) bdeq_push_front(&free_q, tmp_blocks1[pi]);
                for (int32_t ai = 0; ai < n_app; ++ai) bdeq_push_back(&free_q, tmp_blocks2[ai]);
                if (n_free > 0) {
                    if (emit_kv(&kv_buf, step_index, &op_counter, KV_FREE, CAUSE_REQUEST_RELEASE,
                                r, 0, n_free * 16, tmp_blocks3, n_free) < 0) {
                        Py_DECREF(res);
                        Py_DECREF(rec);
                        PyErr_NoMemory();
                        goto cleanup;
                    }
                }
                req_blocks[r].len = 0;
            }
            req_status[r] = REQ_FINISHED;
            req_completed[r] = res_cmp;
            finished_order[finished_total++] = r;
            pending_fin[pending_fin_len++] = r;
        }

        if (PyList_Append(records_out, rec) < 0 || PyList_Append(results_out, res) < 0) {
            Py_DECREF(res);
            Py_DECREF(rec);
            goto cleanup;
        }
        Py_DECREF(res);
        Py_DECREF(rec);
        step_index += 1;
    }

    if (!sync_clock_each_step) {
        if (sync_clock_now(clock_obj, now_ps) < 0) goto cleanup;
    }

    {
        int32_t fq_cnt = 0;
        for (int32_t cur = free_q.head; cur >= 0; cur = free_q.next[cur]) {
            tmp_ordered[fq_cnt++] = cur;
        }
        PyObject *rec_tup = PyList_AsTuple(records_out);
        PyObject *res_tup = PyList_AsTuple(results_out);
        PyObject *adm_ord_tup = PyTuple_New(admitted_len);
        PyObject *req_res_tup = PyTuple_New(finished_total);
        PyObject *kv_bytes = PyBytes_FromStringAndSize((const char *)kv_buf.buf, (Py_ssize_t)kv_buf.len);
        PyObject *adm_ts_bytes = PyBytes_FromStringAndSize(
            (const char *)admitted_ts,
            (Py_ssize_t)((size_t)admitted_len * sizeof(int64_t))
        );
        PyObject *fin_ord_bytes = PyBytes_FromStringAndSize(
            (const char *)finished_order,
            (Py_ssize_t)((size_t)finished_total * sizeof(int32_t))
        );
        PyObject *free_q_bytes = PyBytes_FromStringAndSize(
            (const char *)tmp_ordered,
            (Py_ssize_t)((size_t)fq_cnt * sizeof(int32_t))
        );

        if (!rec_tup || !res_tup || !adm_ord_tup || !req_res_tup ||
            !kv_bytes || !adm_ts_bytes || !fin_ord_bytes || !free_q_bytes) {
            Py_XDECREF(rec_tup); Py_XDECREF(res_tup);
            Py_XDECREF(adm_ord_tup); Py_XDECREF(req_res_tup);
            Py_XDECREF(kv_bytes); Py_XDECREF(adm_ts_bytes);
            Py_XDECREF(fin_ord_bytes); Py_XDECREF(free_q_bytes);
            goto cleanup;
        }

        for (int32_t i = 0; i < admitted_len; ++i) {
            PyObject *rid = PyList_GET_ITEM(req_id_objs, admitted_idx[i]);
            Py_INCREF(rid);
            PyTuple_SET_ITEM(adm_ord_tup, i, rid);
        }

        for (int32_t i = 0; i < finished_total; ++i) {
            int32_t r = finished_order[i];
            PyObject *srr = srr_type->tp_alloc(srr_type, 0);
            if (!srr) {
                Py_DECREF(rec_tup); Py_DECREF(res_tup);
                Py_DECREF(adm_ord_tup); Py_DECREF(req_res_tup);
                Py_DECREF(kv_bytes); Py_DECREF(adm_ts_bytes);
                Py_DECREF(fin_ord_bytes); Py_DECREF(free_q_bytes);
                goto cleanup;
            }
            PyObject *rid = PyList_GET_ITEM(req_id_objs, r);
            PyObject *full_out = PyList_GET_ITEM(full_outputs_list, r);
            Py_ssize_t full_len = PyTuple_GET_SIZE(full_out);
            PyObject *out_toks = NULL;
            if ((Py_ssize_t)req_emitted[r] == full_len) {
                out_toks = full_out;
                Py_INCREF(out_toks);
            } else {
                out_toks = PyTuple_GetSlice(full_out, 0, req_emitted[r]);
                if (!out_toks) {
                    Py_DECREF(srr);
                    Py_DECREF(rec_tup); Py_DECREF(res_tup);
                    Py_DECREF(adm_ord_tup); Py_DECREF(req_res_tup);
                    Py_DECREF(kv_bytes); Py_DECREF(adm_ts_bytes);
                    Py_DECREF(fin_ord_bytes); Py_DECREF(free_q_bytes);
                    goto cleanup;
                }
            }
            set_slot_borrowed(srr, srr_rid, rid);
            *(PyObject **)((char *)srr + srr_out) = out_toks;
            if (set_slot_int64(srr, srr_arr, meta[r].arrived) < 0 ||
                set_slot_int64(srr, srr_fst, req_first_rel[r]) < 0 ||
                set_slot_int64(srr, srr_cmp, req_completed[r]) < 0 ||
                set_slot_int64(srr, srr_pre, req_preemptions[r]) < 0) {
                Py_DECREF(srr);
                Py_DECREF(rec_tup); Py_DECREF(res_tup);
                Py_DECREF(adm_ord_tup); Py_DECREF(req_res_tup);
                Py_DECREF(kv_bytes); Py_DECREF(adm_ts_bytes);
                Py_DECREF(fin_ord_bytes); Py_DECREF(free_q_bytes);
                goto cleanup;
            }
            PyTuple_SET_ITEM(req_res_tup, i, srr);
        }

        ret_tuple = Py_BuildValue(
            "(NNNNNNNNi)",
            rec_tup,
            res_tup,
            adm_ord_tup,
            req_res_tup,
            kv_bytes,
            adm_ts_bytes,
            fin_ord_bytes,
            free_q_bytes,
            (int)admitted_len
        );
    }

cleanup:
    PyBuffer_Release(&meta_view);
    PyBuffer_Release(&hash_view);
    Py_XDECREF(records_out);
    Py_XDECREF(results_out);
    if (req_blocks) {
        for (int32_t i = 0; i < n_reqs; ++i) free(req_blocks[i].data);
    }
    if (prefix_lists) {
        for (int32_t i = 0; i < num_unique_hashes + 2; ++i) free(prefix_lists[i].data);
    }
    free(kv_buf.buf);
    free(req_status); free(req_computed); free(req_emitted); free(req_cached);
    free(req_cached_rep); free(req_preemptions); free(req_first_rel); free(req_has_first_rel);
    free(req_completed); free(req_blocks);
    free(admitted_idx); free(admitted_ts); free(finished_order);
    free(wait_ring); free(running); free(decisions); free(preempted_step);
    free(pending_fin); free(next_fin); free(is_sampled);
    free(blk_ref); free(blk_hash); free(bdeq_prev); free(bdeq_next); free(bdeq_inq);
    free(prefix_lists);
    free(tmp_blocks1); free(tmp_blocks2); free(tmp_blocks3); free(tmp_ordered);
    return ret_tuple;
}

static PyMethodDef LoopAccelMethods[] = {
    {"run_surrogate_loop", run_surrogate_loop, METH_VARARGS, "Execute SurrogateServingLoop in C."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef loop_accel_module = {
    PyModuleDef_HEAD_INIT,
    "_loop_accel",
    "Native CPython C-API steady-loop engine for SurrogateServingLoop.",
    -1,
    LoopAccelMethods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit__loop_accel(void) {
    for (int i = 0; i <= INT_CACHE_MAX; ++i) {
        g_int_cache[i] = PyLong_FromLong(i);
        if (!g_int_cache[i]) return NULL;
    }
    g_str_step_index = PyUnicode_InternFromString("step_index");
    g_str_step_lat = PyUnicode_InternFromString("step_latency_ps");
    g_str_comp_at = PyUnicode_InternFromString("completed_at_ps");
    g_str_priv_now_ps = PyUnicode_InternFromString("_now_ps");
    if (!g_str_step_index || !g_str_step_lat || !g_str_comp_at || !g_str_priv_now_ps) {
        return NULL;
    }
    return PyModule_Create(&loop_accel_module);
}
