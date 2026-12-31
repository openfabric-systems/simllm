#include "simllm/rnic/rnic_cmodel_dpi.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(rnic_dpi_profile_params) == 304, "dpi profile size");
_Static_assert(sizeof(rnic_dpi_config) == 80, "dpi config size");
_Static_assert(sizeof(rnic_dpi_host_memory_config) == 32, "dpi hm config size");
_Static_assert(sizeof(rnic_dpi_rx_service_config) == 48, "dpi rx_service size");
_Static_assert(sizeof(rnic_dpi_wqe) == 48, "dpi wqe size");
_Static_assert(sizeof(rnic_dpi_doorbell_batch) == 32, "dpi doorbell size");
_Static_assert(sizeof(rnic_dpi_packet) == 80, "dpi packet size");
_Static_assert(sizeof(rnic_dpi_rx_result) == 48, "dpi rx_result size");
_Static_assert(sizeof(rnic_dpi_event_info) == 24, "dpi event size");
_Static_assert(sizeof(rnic_dpi_cqe) == 72, "dpi cqe size");
_Static_assert(sizeof(rnic_dpi_counter_set) == 216, "dpi counter_set size");
_Static_assert(
    sizeof(rnic_dpi_nic_counter_set) == 392,
    "dpi nic_counter_set size");
_Static_assert(
    sizeof(rnic_dpi_memory_access_record) == 96,
    "dpi memory_access_record size");
_Static_assert(
    sizeof(rnic_dpi_metadata_accounting_set) == 64,
    "dpi metadata_accounting_set size");
_Static_assert(sizeof(rnic_dpi_replay_options) == 80, "dpi options size");
_Static_assert(sizeof(rnic_dpi_replay_report) == 56, "dpi report size");
_Static_assert(sizeof(rnic_dpi_step_record) == 632, "dpi step_record size");

static int g_failures = 0;

static void check_cond(int cond, const char* msg) {
    if (!cond) {
        ++g_failures;
        fprintf(stderr, "FAIL: %s\n", msg);
    }
}

static void make_path(
    char* out,
    size_t cap,
    const char* dir,
    const char* leaf) {
    const size_t dlen = strlen(dir);
    const char sep = (dlen > 0 && (dir[dlen - 1] == '/' || dir[dlen - 1] == '\\'))
        ? '\0'
        : '/';
    if (sep == '\0') {
        snprintf(out, cap, "%s%s", dir, leaf);
    } else {
        snprintf(out, cap, "%s%c%s", dir, sep, leaf);
    }
}

static int write_text_file(const char* path, const char* content) {
    FILE* fp = fopen(path, "wb");
    if (fp == NULL) {
        return -1;
    }
    const size_t n = strlen(content);
    const size_t written = fwrite(content, 1u, n, fp);
    fclose(fp);
    return written == n ? 0 : -1;
}

static char* read_text_file(const char* path, size_t* out_len) {
    FILE* fp = fopen(path, "rb");
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    const long sz = ftell(fp);
    if (sz < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    char* buf = (char*)malloc((size_t)sz + 1u);
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    const size_t got = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    buf[got] = '\0';
    if (out_len != NULL) {
        *out_len = got;
    }
    return buf;
}

static void record_packetized_trace(
    const char* preset,
    uint64_t messages,
    const char* trace_path) {
    rnic_dpi_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    cfg.qpn = 7u;
    cfg.policy_context_token = 1u;
    cfg.sq_depth = 8u;
    cfg.cq_depth = 16u;
    cfg.packetization = 1u;
    cfg.trace_enabled = 1u;

    void* dev = rnic_dpi_create_preset(preset, &cfg);
    check_cond(dev != NULL, "rnic_dpi_create_preset constructs endpoint");
    if (dev == NULL) {
        return;
    }

    uint64_t pending_tokens[64];
    uint64_t pending_due[64];
    size_t pending_count = 0u;

    uint64_t next_wr = 1u;
    uint64_t completed = 0u;
    uint64_t outstanding = 0u;
    uint64_t now_ps = 0u;
    uint64_t guard = 0u;

    while (completed < messages && guard < 100000u) {
        ++guard;
        size_t write_idx = 0u;
        for (size_t i = 0u; i < pending_count; ++i) {
            if (pending_due[i] <= now_ps) {
                rnic_dpi_event_info ev;
                memset(&ev, 0, sizeof(ev));
                ev.token = pending_tokens[i];
                ev.kind = RNIC_CM_EVENT_PACKET_TX_FINISHED;
                check_cond(
                    rnic_dpi_event(dev, &ev, pending_due[i]) == RNIC_CM_OK,
                    "packet tx_finished accepted");
                ev.kind = RNIC_CM_EVENT_PACKET_RX_ARRIVED;
                check_cond(
                    rnic_dpi_event(dev, &ev, pending_due[i]) == RNIC_CM_OK,
                    "packet rx_arrived accepted");
                ev.kind = RNIC_CM_EVENT_PACKET_DELIVERED;
                check_cond(
                    rnic_dpi_event(dev, &ev, pending_due[i]) == RNIC_CM_OK,
                    "packet delivered accepted");
            } else {
                pending_tokens[write_idx] = pending_tokens[i];
                pending_due[write_idx] = pending_due[i];
                ++write_idx;
            }
        }
        pending_count = write_idx;

        int posted = 0;
        while (next_wr <= messages && outstanding < 4u) {
            rnic_dpi_wqe wqe;
            memset(&wqe, 0, sizeof(wqe));
            wqe.wr_id = next_wr;
            wqe.destination = 2u;
            wqe.payload_bytes = 8192u;
            wqe.sge_count = 1u;
            wqe.signaled = 1u;
            uint64_t wqe_id = 0u;
            const int32_t rc = rnic_dpi_post(dev, &wqe, now_ps, &wqe_id);
            if (rc == RNIC_CM_ERROR_SQ_FULL) {
                break;
            }
            check_cond(rc == RNIC_CM_OK, "rnic_dpi_post succeeds");
            ++next_wr;
            ++outstanding;
            posted = 1;
        }
        if (posted) {
            rnic_dpi_doorbell_batch batch;
            check_cond(
                rnic_dpi_doorbell(dev, now_ps, &batch) == RNIC_CM_OK,
                "rnic_dpi_doorbell succeeds");
        }

        uint64_t changes = 0u;
        check_cond(
            rnic_dpi_progress(dev, now_ps, &changes) == RNIC_CM_OK,
            "rnic_dpi_progress succeeds");

        for (;;) {
            uint32_t has_pkt = 0u;
            rnic_dpi_packet pkt;
            check_cond(
                rnic_dpi_tx_pop_one(dev, &has_pkt, &pkt) == RNIC_CM_OK,
                "rnic_dpi_tx_pop_one succeeds");
            if (!has_pkt) {
                break;
            }
            if (pending_count < 64u) {
                pending_tokens[pending_count] = pkt.token;
                pending_due[pending_count] = pkt.issued_at_ps + 500000u;
                ++pending_count;
            }
        }

        for (;;) {
            uint32_t has_cqe = 0u;
            rnic_dpi_cqe cqe;
            check_cond(
                rnic_dpi_poll_one(dev, now_ps, &has_cqe, &cqe) == RNIC_CM_OK,
                "rnic_dpi_poll_one succeeds");
            if (!has_cqe) {
                break;
            }
            ++completed;
            --outstanding;
        }

        if (completed >= messages) {
            break;
        }
        uint64_t next_dev_ps = 0u;
        const int32_t has_dev_next = rnic_dpi_next_event_ps(dev, &next_dev_ps);
        uint64_t best_next = UINT64_MAX;
        if (has_dev_next == RNIC_CM_OK) {
            best_next = next_dev_ps;
        }
        for (size_t i = 0u; i < pending_count; ++i) {
            if (pending_due[i] < best_next) {
                best_next = pending_due[i];
            }
        }
        if (best_next == UINT64_MAX) {
            break;
        }
        if (best_next > now_ps) {
            now_ps = best_next;
        }
    }

    check_cond(completed == messages, "all messages completed in C driver");
    check_cond(
        rnic_dpi_write_trace(dev, trace_path) == RNIC_CM_OK,
        "rnic_dpi_write_trace writes recorded trace");
    rnic_dpi_destroy(dev);
}

static void test_replay_and_dut_comparison(const char* scratch_dir) {
    char trace_path[512];
    make_path(trace_path, sizeof(trace_path), scratch_dir, "c11_dpi_tx.trace");
    record_packetized_trace("cx5_100g", 8u, trace_path);

    rnic_dpi_replay_report rep;
    rnic_dpi_counter_set dev_cnt;
    rnic_dpi_nic_counter_set nic_cnt;
    const int32_t rc = rnic_dpi_replay_trace_file(
        trace_path, NULL, NULL, NULL, NULL, &rep, &dev_cnt, &nic_cnt);
    check_cond(rc == RNIC_CM_OK, "replay_trace_file returns RNIC_CM_OK");
    check_cond(rep.first_diff_line == 0u, "clean replay has first_diff_line 0");
    check_cond(dev_cnt.posted_wqes == 8u, "replayed 8 posted WQEs");
    check_cond(dev_cnt.tx_packets == 16u, "replayed 16 MTU packets");
    check_cond(dev_cnt.cqes_polled == 8u, "replayed 8 polled CQEs");
    check_cond(dev_cnt.tx_late_releases == 0u, "zero late releases");

    /* Step-by-step replay with simulated DUT counter divergence at line 5. */
    void* sess = rnic_dpi_replay_open(trace_path, NULL, NULL, NULL, NULL);
    check_cond(sess != NULL, "rnic_dpi_replay_open succeeds");
    if (sess != NULL) {
        rnic_dpi_step_record step_rec;
        rnic_dpi_replay_report step_rep;
        uint64_t step_idx = 0u;
        while (rnic_dpi_replay_step(sess, &step_rec, &step_rep) == RNIC_CM_OK
               && !step_rec.at_eof) {
            ++step_idx;
            if (step_idx == 5u) {
                rnic_dpi_counter_set bad_dut = step_rec.counters;
                bad_dut.posted_wqes += 1u;
                const int32_t cmp_rc = rnic_dpi_replay_compare_dut(
                    sess,
                    step_rec.timestamp_ps,
                    &bad_dut,
                    &step_rec.nic_counters,
                    &step_rep);
                check_cond(
                    cmp_rc != RNIC_CM_OK
                        && step_rep.diff_kind == RNIC_DPI_DIFF_COUNTER
                        && step_rep.first_diff_line == step_rec.line_number
                        && strcmp(rnic_dpi_replay_diff_field(sess), "posted_wqes")
                            == 0,
                    "compare_dut localizes counter fault to exact trace line");
                break;
            }
            check_cond(
                rnic_dpi_replay_compare_dut(
                    sess,
                    step_rec.timestamp_ps,
                    &step_rec.counters,
                    &step_rec.nic_counters,
                    &step_rep)
                    == RNIC_CM_OK,
                "compare_dut passes on matching golden counters");
        }
        rnic_dpi_replay_close(sess);
    }

    /* Prefix truncation replay: truncate after first 12 lines. */
    size_t full_len = 0u;
    char* full_text = read_text_file(trace_path, &full_len);
    check_cond(full_text != NULL && full_len > 0u, "read recorded trace");
    if (full_text != NULL) {
        size_t newlines = 0u;
        size_t cut = 0u;
        while (cut < full_len && newlines < 12u) {
            if (full_text[cut] == '\n') {
                ++newlines;
            }
            ++cut;
        }
        full_text[cut] = '\0';
        char prefix_path[512];
        make_path(
            prefix_path, sizeof(prefix_path), scratch_dir, "c11_prefix.trace");
        check_cond(
            write_text_file(prefix_path, full_text) == 0,
            "write 12-line prefix trace");
        rnic_dpi_replay_report prep;
        check_cond(
            rnic_dpi_replay_trace_file(
                prefix_path, NULL, NULL, NULL, NULL, &prep, NULL, NULL)
                    == RNIC_CM_OK
                && prep.first_diff_line == 0u
                && prep.lines_replayed == 12u,
            "12-line prefix replays cleanly through DPI-C");
        free(full_text);
    }
}

static void test_serialized_rx_and_refusals(const char* scratch_dir) {
    rnic_dpi_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    cfg.qpn = 7u;
    cfg.policy_context_token = 1u;
    cfg.sq_depth = 16u;
    cfg.cq_depth = 32u;
    cfg.packetization = 1u;
    cfg.receive = 1u;
    cfg.trace_enabled = 1u;

    rnic_dpi_rx_service_config svc;
    memset(&svc, 0, sizeof(svc));
    svc.version = SIMLLM_RNIC_CM_RX_SERVICE_VERSION;
    svc.mode = RNIC_CM_RX_SERVICE_SERIALIZED_PACKET_BEATS;
    svc.ready_semantics = RNIC_CM_RX_READY_CONTINUOUS;
    svc.beat_bytes = 64u;
    svc.period_ps = 5000u;
    svc.phase_ps = 2500u;
    svc.token_capacity_bytes = 4224u;

    void* dev = rnic_dpi_create_preset_with_rx_service("cx5_100g", &cfg, &svc);
    check_cond(dev != NULL, "serialized rx_service endpoint constructs via DPI");
    if (dev != NULL) {
        rnic_dpi_packet pkt;
        memset(&pkt, 0, sizeof(pkt));
        pkt.kind = RNIC_CM_PACKET_DATA;
        pkt.service = RNIC_CM_SERVICE_UD;
        pkt.qpn = 7u;
        pkt.payload_bytes = 64u;
        pkt.wire_bytes = 64u;
        rnic_dpi_rx_result rx_res;
        check_cond(
            rnic_dpi_rx_packet(dev, &pkt, 2500u, &rx_res) == RNIC_CM_OK,
            "rx_packet at 2500 ps accepted");
        uint64_t next_ps = 0u;
        check_cond(
            rnic_dpi_next_event_ps(dev, &next_ps) == RNIC_CM_OK
                && next_ps == 12500u,
            "serialized beat deadline at 12500 ps");
        uint64_t changes = 0u;
        check_cond(
            rnic_dpi_progress(dev, 12500u, &changes) == RNIC_CM_OK,
            "progress to 12500 ps");

        /* Check all 74 named counters via rnic_dpi_counter_by_name. */
        check_cond(
            rnic_dpi_counter_count() == SIMLLM_RNIC_DPI_TOTAL_COUNTER_COUNT,
            "counter_count == 74");
        for (uint32_t i = 0u; i < rnic_dpi_counter_count(); ++i) {
            const char* cname = rnic_dpi_counter_name_at(i);
            uint64_t val = 0u;
            check_cond(
                cname[0] != '\0'
                    && rnic_dpi_counter_by_name(dev, cname, &val) == RNIC_CM_OK,
                "named counter query succeeds");
        }
        uint64_t dummy = 0u;
        check_cond(
            rnic_dpi_counter_by_name(dev, "nonexistent_counter", &dummy)
                == RNIC_CM_ERROR_ARGUMENT,
            "unknown counter name rejected");

        char rx_trace[512];
        make_path(rx_trace, sizeof(rx_trace), scratch_dir, "c11_rx_svc.trace");
        check_cond(
            rnic_dpi_write_trace(dev, rx_trace) == RNIC_CM_OK,
            "write serialized rx trace");
        rnic_dpi_destroy(dev);

        rnic_dpi_replay_report rep;
        rnic_dpi_nic_counter_set nic_cnt;
        check_cond(
            rnic_dpi_replay_trace_file(
                rx_trace, NULL, NULL, NULL, NULL, &rep, NULL, &nic_cnt)
                    == RNIC_CM_OK
                && rep.first_diff_line == 0u
                && nic_cnt.rx_packets_delivered == 1u
                && nic_cnt.rx_ingress_occupancy_bytes == 0u,
            "serialized rx_service trace replays from header alone");
    }

    /* Bad sha256 fails closed at line 1. */
    char bad_sha_path[512];
    make_path(
        bad_sha_path, sizeof(bad_sha_path), scratch_dir, "c11_bad_sha.trace");
    check_cond(
        write_text_file(
            bad_sha_path,
            "0 create profile=cx5_100g "
            "sha256=0000000000000000000000000000000000000000000000000000000000000000 "
            "sq_depth=4 cq_depth=8 qpn=7 packetization=0\n")
            == 0,
        "write bad sha256 trace");
    rnic_dpi_replay_report bad_rep;
    check_cond(
        rnic_dpi_replay_trace_file(
            bad_sha_path, NULL, NULL, NULL, NULL, &bad_rep, NULL, NULL)
                != RNIC_CM_OK
            && bad_rep.diff_kind == RNIC_DPI_DIFF_HEADER
            && bad_rep.first_diff_line == 1u,
        "mismatched sha256 fails closed at line 1");
}

static void test_facade_extensions_and_host_memory(const char* scratch_dir) {
    /* Exact wire headers + ANOM-02 + max_inflight_packets trace replay. */
    rnic_dpi_profile_params prof;
    check_cond(
        rnic_dpi_profile_preset("cx5_100g", &prof) == RNIC_CM_OK
            && prof.exact_wire_headers == 0u,
        "dpi preset defaults exact_wire_headers to 0");
    prof.exact_wire_headers = 1u;

    rnic_dpi_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    cfg.qpn = 17u;
    cfg.policy_context_token = 1u;
    cfg.sq_depth = 8u;
    cfg.cq_depth = 16u;
    cfg.packetization = 1u;
    cfg.trace_enabled = 1u;
    cfg.max_inflight_packets = 2u;

    void* ex_dev = rnic_dpi_create("cx5_exact_c11", "", &prof, &cfg);
    check_cond(ex_dev != NULL, "rnic_dpi_create with exact_wire_headers=1");
    if (ex_dev != NULL) {
        check_cond(
            rnic_dpi_set_inflight_limits(ex_dev, 8u, 0u, 2u) == RNIC_CM_OK,
            "rnic_dpi_set_inflight_limits on idle endpoint succeeds");

        rnic_dpi_wqe w1;
        memset(&w1, 0, sizeof(w1));
        w1.wr_id = 1u;
        w1.destination = 2u;
        w1.payload_bytes = 1024u;
        w1.sge_count = 2u;
        w1.opcode = RNIC_CM_OPCODE_SEND;
        w1.signaled = 1u;

        rnic_dpi_wqe w2;
        memset(&w2, 0, sizeof(w2));
        w2.wr_id = 2u;
        w2.destination = 2u;
        w2.payload_bytes = 8192u;
        w2.sge_count = 1u;
        w2.opcode = RNIC_CM_OPCODE_RDMA_WRITE_WITH_IMM;
        w2.signaled = 1u;

        uint64_t id1 = 0u;
        uint64_t id2 = 0u;
        check_cond(
            rnic_dpi_post(ex_dev, &w1, 0u, &id1) == RNIC_CM_OK
                && rnic_dpi_post(ex_dev, &w2, 0u, &id2) == RNIC_CM_OK,
            "rnic_dpi_post multi-opcode WQEs");
        rnic_dpi_doorbell_batch db;
        rnic_dpi_doorbell(ex_dev, 0u, &db);

        uint64_t pending_tok[16];
        uint64_t pending_due[16];
        size_t pending_n = 0u;
        uint64_t completed = 0u;
        uint64_t now_ps = 0u;
        uint64_t peak_inflight_pkts = 0u;
        for (uint32_t guard = 0u; completed < 2u && guard < 256u; ++guard) {
            size_t wr = 0u;
            for (size_t i = 0u; i < pending_n; ++i) {
                if (pending_due[i] <= now_ps) {
                    rnic_dpi_event_info ev;
                    memset(&ev, 0, sizeof(ev));
                    ev.token = pending_tok[i];
                    ev.kind = RNIC_CM_EVENT_PACKET_TX_FINISHED;
                    rnic_dpi_event(ex_dev, &ev, pending_due[i]);
                    ev.kind = RNIC_CM_EVENT_PACKET_RX_ARRIVED;
                    rnic_dpi_event(ex_dev, &ev, pending_due[i]);
                    ev.kind = RNIC_CM_EVENT_PACKET_DELIVERED;
                    rnic_dpi_event(ex_dev, &ev, pending_due[i]);
                } else {
                    pending_tok[wr] = pending_tok[i];
                    pending_due[wr] = pending_due[i];
                    ++wr;
                }
            }
            pending_n = wr;

            uint64_t ch = 0u;
            rnic_dpi_progress(ex_dev, now_ps, &ch);
            for (;;) {
                uint32_t has_p = 0u;
                rnic_dpi_packet pkt;
                rnic_dpi_tx_pop_one(ex_dev, &has_p, &pkt);
                if (!has_p) {
                    break;
                }
                pending_tok[pending_n] = pkt.token;
                pending_due[pending_n] = pkt.issued_at_ps + 2600000u;
                ++pending_n;
            }
            uint64_t cur_inflight = 0u;
            rnic_dpi_counter_by_name(
                ex_dev, "tx_inflight_packets", &cur_inflight);
            if (cur_inflight > peak_inflight_pkts) {
                peak_inflight_pkts = cur_inflight;
            }
            for (;;) {
                uint32_t has_c = 0u;
                rnic_dpi_cqe cqe;
                rnic_dpi_poll_one(ex_dev, now_ps, &has_c, &cqe);
                if (!has_c) {
                    break;
                }
                ++completed;
            }
            if (completed >= 2u) {
                break;
            }
            uint64_t best = UINT64_MAX;
            uint64_t dev_next = 0u;
            if (rnic_dpi_next_event_ps(ex_dev, &dev_next) == RNIC_CM_OK) {
                best = dev_next;
            }
            for (size_t i = 0u; i < pending_n; ++i) {
                if (pending_due[i] < best) {
                    best = pending_due[i];
                }
            }
            if (best == UINT64_MAX) {
                break;
            }
            if (best > now_ps) {
                now_ps = best;
            }
        }
        check_cond(
            completed == 2u && peak_inflight_pkts == 2u,
            "DPI packet window caps peak tx_inflight_packets at 2");

        char ex_trace[512];
        make_path(
            ex_trace, sizeof(ex_trace), scratch_dir, "c11_exact_hdr.trace");
        check_cond(
            rnic_dpi_write_trace(ex_dev, ex_trace) == RNIC_CM_OK,
            "write exact_wire_headers trace");
        rnic_dpi_destroy(ex_dev);

        rnic_dpi_replay_options opts;
        memset(&opts, 0, sizeof(opts));
        opts.version = SIMLLM_RNIC_DPI_ABI_VERSION;
        opts.use_caller_profile = 1u;
        opts.has_config_overrides = 1u;
        opts.policy_context_token = 1u;
        opts.max_inflight_packets = 2u;
        rnic_dpi_replay_report rep;
        rnic_dpi_counter_set dcnt;
        check_cond(
            rnic_dpi_replay_trace_file(
                ex_trace,
                &opts,
                "cx5_exact_c11",
                "",
                &prof,
                &rep,
                &dcnt,
                NULL)
                    == RNIC_CM_OK
                && rep.first_diff_line == 0u
                && dcnt.tx_packets == 4u
                && dcnt.tx_wire_bytes == 1148u + 8192u + 78u + 66u,
            "exact_wire_headers + ANOM-02 trace replays with 0 diff lines");
    }

    /* Host-memory DPI-C inspection. */
    rnic_dpi_config hm_ep;
    memset(&hm_ep, 0, sizeof(hm_ep));
    hm_ep.version = SIMLLM_RNIC_CM_ABI_VERSION;
    hm_ep.qpn = 19u;
    hm_ep.policy_context_token = 1u;
    hm_ep.sq_depth = 8u;
    hm_ep.cq_depth = 16u;
    hm_ep.packetization = 1u;
    rnic_dpi_host_memory_config hm_cfg;
    memset(&hm_cfg, 0, sizeof(hm_cfg));
    hm_cfg.version = SIMLLM_RNIC_CM_HOST_MEMORY_VERSION;
    hm_cfg.mkey = 77u;
    hm_cfg.data_allocation_id = 16u;
    hm_cfg.page_size_bytes = 4096u;
    hm_cfg.page_count = 2u;

    void* hm_dev =
        rnic_dpi_create_preset_with_host_memory("cx5_100g", &hm_ep, &hm_cfg);
    check_cond(hm_dev != NULL, "rnic_dpi_create_preset_with_host_memory");
    if (hm_dev != NULL) {
        rnic_dpi_wqe wqe;
        memset(&wqe, 0, sizeof(wqe));
        wqe.wr_id = 1u;
        wqe.destination = 2u;
        wqe.payload_bytes = 64u;
        wqe.sge_count = 1u;
        wqe.signaled = 1u;
        uint64_t wid = 0u;
        check_cond(
            rnic_dpi_post_data_region(hm_dev, &wqe, 16u, 77u, 4096u, 0u, &wid)
                == RNIC_CM_OK,
            "rnic_dpi_post_data_region succeeds");
        rnic_dpi_doorbell_batch db;
        rnic_dpi_doorbell(hm_dev, 0u, &db);
        uint64_t p_tok[8];
        uint64_t p_due[8];
        size_t p_n = 0u;
        uint64_t now_ps = 0u;
        uint32_t polled_ok = 0u;
        for (uint32_t guard = 0u; guard < 128u && !polled_ok; ++guard) {
            size_t wr = 0u;
            for (size_t i = 0u; i < p_n; ++i) {
                if (p_due[i] <= now_ps) {
                    rnic_dpi_event_info ev;
                    memset(&ev, 0, sizeof(ev));
                    ev.token = p_tok[i];
                    ev.kind = RNIC_CM_EVENT_PACKET_TX_FINISHED;
                    rnic_dpi_event(hm_dev, &ev, p_due[i]);
                    ev.kind = RNIC_CM_EVENT_PACKET_RX_ARRIVED;
                    rnic_dpi_event(hm_dev, &ev, p_due[i]);
                    ev.kind = RNIC_CM_EVENT_PACKET_DELIVERED;
                    rnic_dpi_event(hm_dev, &ev, p_due[i]);
                } else {
                    p_tok[wr] = p_tok[i];
                    p_due[wr] = p_due[i];
                    ++wr;
                }
            }
            p_n = wr;
            uint64_t ch = 0u;
            rnic_dpi_progress(hm_dev, now_ps, &ch);
            for (;;) {
                uint32_t has_p = 0u;
                rnic_dpi_packet pkt;
                rnic_dpi_tx_pop_one(hm_dev, &has_p, &pkt);
                if (!has_p) {
                    break;
                }
                p_tok[p_n] = pkt.token;
                p_due[p_n] = pkt.issued_at_ps + 10000u;
                ++p_n;
            }
            uint32_t has_c = 0u;
            rnic_dpi_cqe cqe;
            rnic_dpi_poll_one(hm_dev, now_ps, &has_c, &cqe);
            if (has_c) {
                polled_ok = 1u;
                break;
            }
            uint64_t best = UINT64_MAX;
            uint64_t next_ps = 0u;
            if (rnic_dpi_next_event_ps(hm_dev, &next_ps) == RNIC_CM_OK) {
                best = next_ps;
            }
            for (size_t i = 0u; i < p_n; ++i) {
                if (p_due[i] < best) {
                    best = p_due[i];
                }
            }
            if (best == UINT64_MAX) {
                break;
            }
            if (best > now_ps) {
                now_ps = best;
            }
        }
        uint64_t rec_cnt = 0u;
        rnic_dpi_memory_access_record drec;
        rnic_dpi_metadata_accounting_set meta;
        check_cond(
            rnic_dpi_memory_access_count(hm_dev, &rec_cnt) == RNIC_CM_OK
                && rec_cnt == 4u
                && rnic_dpi_memory_access_at(hm_dev, 2u, &drec) == RNIC_CM_OK
                && drec.object_kind == RNIC_CM_MEM_OBJ_DATA_REGION
                && drec.mkey == 77u
                && drec.page_index == 1u
                && drec.stage_count == 3u
                && rnic_dpi_metadata_accounting(hm_dev, &meta) == RNIC_CM_OK
                && meta.mtt_mpt_transactions == 4u
                && meta.mtt_mpt_useful_bytes == 88u
                && meta.qpc_icm_transactions == 1u
                && meta.qpc_icm_useful_bytes == 256u,
            "DPI host-memory ledger and metadata accounting match");
        rnic_dpi_destroy(hm_dev);
    }
}

static void test_rx_refinements_and_staged_dcqcn_dpi(void) {
    rnic_dpi_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.version = SIMLLM_RNIC_CM_ABI_VERSION;
    cfg.qpn = 71u;
    cfg.policy_context_token = 1u;
    cfg.sq_depth = 8u;
    cfg.cq_depth = 16u;
    cfg.packetization = 1u;
    cfg.receive = 1u;
    cfg.congestion_control = 1u;
    cfg.receive_refinements = (uint8_t)(
        RNIC_CM_RX_REFINE_ACK_MSN | RNIC_CM_RX_REFINE_ACK_COALESCING
        | RNIC_CM_RX_REFINE_RQ_RNR);
    cfg.staged_dcqcn = 1u;

    void* dev = rnic_dpi_create_preset("cx5_100g", &cfg);
    check_cond(dev != NULL, "rnic_dpi_create_preset with refinements + staged_dcqcn");
    if (dev == NULL) {
        return;
    }
    check_cond(
        rnic_dpi_set_rx_refinements(
            dev,
            (uint8_t)(
                RNIC_CM_RX_REFINE_ACK_MSN | RNIC_CM_RX_REFINE_ACK_COALESCING
                | RNIC_CM_RX_REFINE_RQ_RNR),
            2u,
            1000000u)
            == RNIC_CM_OK,
        "rnic_dpi_set_rx_refinements succeeds");
    check_cond(
        rnic_dpi_post_recv(dev, 71u, 1u) == RNIC_CM_OK,
        "rnic_dpi_post_recv succeeds");
    uint64_t rq_avail = 0u;
    check_cond(
        rnic_dpi_rq_available(dev, 71u, &rq_avail) == RNIC_CM_OK
            && rq_avail == 1u,
        "rnic_dpi_rq_available reads 1");

    rnic_dpi_packet pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.kind = RNIC_CM_PACKET_DATA;
    pkt.service = RNIC_CM_SERVICE_RC;
    pkt.qpn = 71u;
    pkt.destination = 2u;
    pkt.psn = 0u;
    pkt.payload_bytes = 256u;
    pkt.wire_bytes = 320u;
    pkt.last_of_message = 1u;
    rnic_dpi_rx_result res;
    check_cond(
        rnic_dpi_rx_packet_opcode(
            dev, &pkt, RNIC_CM_OPCODE_SEND, 0u, &res)
                == RNIC_CM_OK
            && res.has_reply == 0u,
        "first coalesced packet suppresses immediate ACK");
    uint64_t next_ps = 0u;
    check_cond(
        rnic_dpi_next_event_ps(dev, &next_ps) == RNIC_CM_OK
            && next_ps == 1000000u,
        "coalesced ACK advertises hold deadline");
    uint64_t ch = 0u;
    rnic_dpi_progress(dev, 1000000u, &ch);
    uint32_t has_rep = 0u;
    rnic_dpi_rx_result popped;
    check_cond(
        rnic_dpi_rx_pop_reply(dev, &has_rep, &popped) == RNIC_CM_OK
            && has_rep == 1u && popped.reply_psn == 0u
            && popped.reply_msn == 1u,
        "rnic_dpi_rx_pop_reply drains timer-flushed coalesced ACK");

    rnic_dpi_event_info cnp;
    memset(&cnp, 0, sizeof(cnp));
    cnp.kind = RNIC_CM_EVENT_CNP_RECEIVED;
    check_cond(rnic_dpi_event(dev, &cnp, 1000000u) == RNIC_CM_OK, "DPI CNP event");
    uint64_t sr = 0u;
    uint64_t rt = 0u;
    check_cond(
        rnic_dpi_counter_by_name(dev, "roce_slow_restart", &sr) == RNIC_CM_OK
            && sr == 1u
            && rnic_dpi_counter_by_name(dev, "rp_target_rate_bps", &rt)
                == RNIC_CM_OK
            && rt > 0u,
        "DPI reaction-point internal state counters readable by name");
    rnic_dpi_destroy(dev);
}

int main(int argc, char** argv) {
    const char* scratch_dir = argc >= 2 ? argv[1] : ".";
    test_replay_and_dut_comparison(scratch_dir);
    test_serialized_rx_and_refusals(scratch_dir);
    test_facade_extensions_and_host_memory(scratch_dir);
    test_rx_refinements_and_staged_dcqcn_dpi();
    if (g_failures != 0) {
        fprintf(stderr, "%d C11 DPI-C checks failed\n", g_failures);
        return 1;
    }
    printf("RNIC C11 DPI-C replay checks passed\n");
    return 0;
}
