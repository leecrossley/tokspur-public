// Exercise real streaming completions against a deterministic V2 worker.
// Each job keeps its own connection state. A permit below admits exactly
// one worker packet, including all parser and SSE work before the next one.
use super::*;
use std::cell::Cell;
use std::sync::mpsc;

#[derive(Debug, PartialEq)]
struct Trace {
    commands: Vec<Json>,
    choices: Vec<Json>,
    committed: Vec<u32>,
    generation: Json,
}

fn ids(bytes: &[u8]) -> Vec<u32> {
    bytes.iter().map(|&byte| u32::from(byte) + 4).collect()
}

fn live_ready() -> Json {
    let mut ready = parked_mtp_ready();
    if let Json::Object(fields) = &mut ready {
        for (key, value) in [
            ("native_mtp_carry_scope", Json::from("http-generation-v2")),
            (
                "native_mtp_protocol",
                Json::from("native-dflash2-depth7-lookahead-v2"),
            ),
            ("native_mtp_depth", Json::integer(7)),
            ("live_prompt_points", Json::Bool(true)),
            ("live_prefill_plan_v2", Json::Bool(true)),
            ("native_drafter", Json::from("dflash2")),
            ("native_prefill_output_policy", Json::from("final-input-v1")),
            ("native_mtp_draft_attention", Json::from("split16")),
        ] {
            fields.retain(|(k, _)| k != key.as_bytes());
            fields.push((key.as_bytes().to_vec(), value));
        }
    }
    ready
}

fn plan_reply(slot: u8, length: usize, chunks: &[usize]) -> Json {
    plan_with_restore(slot, length, chunks, 0)
}

fn plan_with_restore(slot: u8, length: usize, chunks: &[usize], restored: u64) -> Json {
    Json::new_object([
        ("event", Json::from("live_prefill_plan")),
        ("length", Json::integer(length as u64)),
        ("slot", Json::integer(u64::from(slot))),
        ("restored", Json::integer(restored)),
        (
            "chunks",
            Json::Array(chunks.iter().map(|&n| Json::integer(n as u64)).collect()),
        ),
    ])
}

fn run_lane(slot: u8, qwen4: bool, interrupt: bool, preempt: bool, permit: impl FnMut()) -> Trace {
    run_bound_lane(slot, qwen4, interrupt, preempt, None, None, permit)
}

// With a binding, slot 3 retains the exact prompt spelling and slot 2
// receives that same spelling plus its own separately rendered suffix.
fn run_bound_lane(
    slot: u8,
    qwen4: bool,
    interrupt: bool,
    preempt: bool,
    binding: Option<&[u32]>,
    drained: Option<&Json>,
    permit: impl FnMut(),
) -> Trace {
    let input = PrefillFixture {
        binding,
        drained,
        ..Default::default()
    };
    run_fixture(slot, qwen4, interrupt, preempt, input, permit)
}

#[derive(Default)]
struct PrefillFixture<'a> {
    binding: Option<&'a [u32]>,
    drained: Option<&'a Json>,
    // Some runs a long, ordinary prompt either cold or with a page hit.
    page: Option<bool>,
    latest: Option<LatestCase>,
}

#[derive(Clone, Copy)]
enum LatestCase {
    Streaming,
    Idle,
    Buffered(u32),
    PartialUtf8,
}

fn run_fixture(
    slot: u8,
    qwen4: bool,
    interrupt: bool,
    preempt: bool,
    input: PrefillFixture<'_>,
    mut permit: impl FnMut(),
) -> Trace {
    let PrefillFixture {
        binding,
        drained,
        page,
        latest,
    } = input;
    let terminal = match latest {
        Some(LatestCase::Buffered(id)) => Some(id),
        _ => None,
    };
    let stream = terminal.is_none();
    let partial = matches!(latest, Some(LatestCase::PartialUtf8));
    let requested = latest.is_some() && !matches!(latest, Some(LatestCase::Idle));
    let drain_latest = requested && stream;
    let mut ready = live_ready();
    if page.is_some()
        && let Json::Object(fields) = &mut ready
    {
        for (key, value) in [
            ("native_mtp_input_packet_max", Json::integer(8192)),
            ("native_mtp_priming_batch_capacity", Json::integer(2048)),
            ("live_gpu_lanes_v1", Json::Bool(true)),
            ("live_prompt_forks_v1", Json::Bool(true)),
            ("live_page_restore_v1", Json::Bool(true)),
            ("context_length", Json::integer(32_768)),
        ] {
            fields.retain(|(k, _)| k != key.as_bytes());
            fields.push((key.as_bytes().to_vec(), value));
        }
    }
    let child = binding.is_some() && slot == 2;
    let inherited = if child { binding.unwrap().len() } else { 0 };
    if binding.is_some()
        && let Json::Object(fields) = &mut ready
    {
        fields.extend([
            (b"live_gpu_lanes_v1".to_vec(), Json::Bool(true)),
            (b"live_prompt_forks_v1".to_vec(), Json::Bool(true)),
            (b"context_length".to_vec(), Json::integer(32_768)),
        ]);
        if latest.is_some() {
            assert!(!child && slot == 3);
            fields.push((b"live_latest_forks_v1".to_vec(), Json::Bool(true)));
        }
    }
    let mut text = parked_reasoning_codec();
    text.control_ids = vec![280, 281, 282, 283];
    let tag = b'A' + slot;
    // The trusted header on lane 3 starts inside the second input packet
    // and ends in the third. Its cut must not introduce a new boundary.
    let mut prompt = match binding {
        Some(prefix) if child => [prefix, &ids(&[tag; 40])].concat(),
        Some(prefix) => prefix.to_vec(),
        None if page.is_some() => ids(&[tag; 2624]),
        None => ids(&vec![tag; if slot == 3 { 1022 } else { 40 }]),
    };
    let cut = prompt.len();
    prompt.push(text.admission.im_start);
    let header = generation_prompt_segments(qwen4, false).concat();
    prompt.extend(ids(header.strip_prefix(b"<|im_start|>").unwrap()));
    let chunks = match (preempt, slot) {
        (true, _) if page.is_some() => vec![2048, 512, prompt.len() - 2560],
        (true, 2) => vec![19, prompt.len() - inherited - 19],
        (true, 3) => vec![310, 202, 512, prompt.len() - 1024],
        _ => prompt.chunks(512).map(<[u32]>::len).collect(),
    };
    let encoded = prompt.clone();
    text.encode = Box::new(move |_| Ok(encoded.clone()));
    if child {
        text.render = Box::new(|_| panic!("trusted child IDs must not be rendered again"));
        text.encode = Box::new(|_| panic!("trusted child IDs must not be encoded again"));
    }
    let mut session = ServeSession::new(
        text,
        SessionOptions {
            mtp_ready: ready.clone(),
            lane_parking: true,
            qwen4,
            repetition_guard: true,
            ..SessionOptions::default()
        },
    )
    .unwrap();
    session.set_live_forks(true);
    // Simulate a previous generation in the same slot. Invalidation (e.g.
    // after a disconnect) must not rewind the worker's generation identity.
    let mut prior = if preempt && binding.is_none() { 7 } else { 0 };
    let mut prior_primes = 0;
    if preempt {
        session.mtp_generation_id = 7;
        session.invalidate();
    }
    session.set_live_preemption(preempt);
    if let Some(reply) = drained {
        assert!(child && session.mtp_resync);
        session.reconcile_live_lane(reply).unwrap();
        assert!(!session.mtp_resync && !session.reusable);
        assert_eq!(&session.mtp_previous, reply);
        assert_eq!(session.mtp_generation_id, 8);
        prior = 8;
        prior_primes = 17;
    } else if binding.is_some() {
        session.reset_released_live_slot();
        assert!(!session.mtp_resync);
        assert_eq!(session.mtp_previous, ready);
        assert_eq!(session.mtp_generation_id, 0);
    }
    session.set_live_prompt_retention(slot % 2 == 1);
    let (publish, published) = mpsc::channel();
    if child {
        session.set_live_child(3, 9, 11, inherited, prompt.clone());
    } else if binding.is_some() {
        session.set_live_parent(3, 9, 11, move |prefix| {
            publish.send(prefix).unwrap();
            Ok(())
        });
        if latest.is_some() {
            session.set_live_latest_interest(move || requested);
        }
    }
    session.set_phase_stamps(true);
    let seed = 123 + u64::from(slot);
    let budget = if slot == 1 { 72 } else { 64 };
    let request = Json::new_object([
        ("model", Json::from("tokspur")),
        ("temperature", Json::integer(0)),
        ("max_tokens", Json::integer(budget as u64)),
        ("seed", Json::integer(seed)),
        ("stream", Json::Bool(stream)),
        ("enable_thinking", Json::Bool(false)),
        (
            "messages",
            Json::Array(vec![Json::new_object([
                ("role", Json::from("user")),
                ("content", Json::from([tag].as_slice())),
            ])]),
        ),
    ]);
    // Only slot 1 reaches the repetition limit. The others have distinct
    // IDs and a three-byte UTF-8 scalar that crosses a packet boundary.
    let mut answer = [tag; 64];
    if slot != 1 {
        answer = *b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-_";
        answer.rotate_left(slot as usize);
        answer[7..10].copy_from_slice("€".as_bytes());
    }
    if partial {
        answer[63] = 0xe2;
    }
    let mut output = ids(&answer);
    if let Some(id) = terminal {
        output[63] = id;
    }
    let response_id = format!("live-{slot}");
    let mut commands = Vec::new();
    let mut choices = Vec::new();
    let mut visible = Vec::<u8>::new();
    let visible_len = Cell::new(0);
    let mut publications = Vec::new();
    let mut committed = inherited as u64;
    let mut emitted = 0_usize;
    let mut rounds = 0_u64;
    let mut overflow = 0_usize;
    let mut carry = false;
    let speculative = preempt && slot != 1;
    let interrupt_prefill = interrupt && (slot == 3 || page.is_some());
    let mut input_batches = 0_usize;
    let mut probes = 0_usize;
    let mut drain = false;
    // Exercise a full-prompt replay beside unrelated cold and retained
    // siblings. The known reset IDs and all generation frontiers must match.
    let restored = if let Some(hit) = page {
        u64::from(hit) * 2048
    } else if preempt && slot == 0 {
        prompt.len() as u64
    } else {
        0
    };
    let cancelled = Cell::new(false);
    let mut target = |job: &Json, event: TokenCallback<'_>| -> Result<Json> {
        if let Some(ids) = job.find("live_publish_latest")? {
            assert!(drain_latest && emitted < budget && overflow == 0);
            assert_eq!(visible_len.get(), emitted);
            assert!(std::str::from_utf8(&answer[..emitted]).is_ok());
            assert_eq!(job.object()?.len(), 1);
            assert_eq!(ids.array()?.len(), committed as usize);
            let expected = prompt.iter().chain(&output[..emitted]);
            for (id, &expected) in ids.array()?.iter().zip(expected) {
                assert_eq!(id.unsigned_integer()?, u64::from(expected));
            }
            publications.push(emitted);
            return Ok(Json::new_object([("sealed", Json::Bool(emitted > 4))]));
        }
        // Control traffic never consumes a worker permit. Only lane 2 has
        // background grants, on alternate eligible packets.
        if job.find("live_publication_probe")?.is_some() {
            assert_eq!(
                job,
                &Json::new_object([(
                    "live_publication_probe",
                    Json::integer((budget - emitted - overflow) as u64)
                )])
            );
            assert!(speculative && !drain && overflow == 3);
            assert!(budget - emitted - overflow > 8);
            probes += 1;
            drain = slot == 2 && probes % 2 == 1;
            return Ok(Json::new_object([("drain", Json::Bool(drain))]));
        }
        permit();
        commands.push(job.clone());
        if preempt && commands.len() == 1 {
            assert_eq!(job.object()?.len(), 2 + usize::from(binding.is_some()));
            assert_eq!(field(job, "retain_live_prompt")?.boolean()?, slot % 2 == 1);
            let requested = field(job, "live_prefill_plan")?.array()?;
            assert_eq!(requested.len(), prompt.len());
            for (id, &expected) in requested.iter().zip(&prompt) {
                assert_eq!(id.unsigned_integer()?, u64::from(expected));
            }
            let mut ack = plan_with_restore(slot, prompt.len(), &chunks, restored);
            if let Some(prefix) = binding
                && let Json::Object(fields) = &mut ack
            {
                let root = field(job, "live_root")?;
                for (name, value) in [
                    ("slot", 3),
                    ("epoch", 9),
                    ("generation", 11),
                    ("cut", prefix.len() as u64),
                ] {
                    assert_eq!(field(root, name)?.unsigned_integer()?, value);
                }
                fields.push((b"live_root".to_vec(), root.clone()));
                fields.push((b"inherited".to_vec(), Json::integer(inherited as u64)));
            }
            return Ok(ack);
        }
        let count = field(job, "generate")?.unsigned_integer()? as usize;
        let inputs = field(job, "tokens")?.array()?;
        let prefill = !inputs.is_empty();
        let final_input = prefill && committed as usize + inputs.len() == prompt.len();
        let abort = count == 0 && !prefill;
        assert_eq!(
            job.find("retain_live_prompt")?
                .map(Json::boolean)
                .transpose()?,
            (final_input && slot % 2 == 1).then_some(true)
        );
        if prefill {
            assert_eq!(count, 0);
            assert_eq!(field(job, "reset")?.boolean()?, input_batches == 0);
            assert_eq!(field(job, "prefill_final")?.boolean()?, final_input);
            for name in [
                "retry_prompt",
                "transient_verifier",
                "lane_inherit_seed",
                "mtp_generation",
            ] {
                assert!(job.find(name)?.is_none());
            }
            assert_eq!(
                job.find("live_inherited")?
                    .map(Json::unsigned_integer)
                    .transpose()?,
                (child && input_batches == 0).then_some(inherited as u64)
            );
            assert!(published.try_recv().is_err());
            if input_batches == 0 && !final_input && !child {
                let all = field(job, "lane_prompt")?.array()?;
                assert_eq!(all.len(), prompt.len());
                for (actual, &id) in all.iter().zip(&prompt) {
                    assert_eq!(actual.unsigned_integer()?, u64::from(id));
                }
            } else {
                assert!(job.find("lane_prompt")?.is_none());
            }
            assert_eq!(inputs.len(), chunks[input_batches]);
            for (actual, &id) in inputs.iter().zip(&prompt[committed as usize..]) {
                assert_eq!(actual.unsigned_integer()?, u64::from(id));
            }
            input_batches += 1;
            committed += inputs.len() as u64;
        } else if abort {
            assert_eq!((slot, emitted), (1, 64));
            let scope = field(job, "mtp_generation")?;
            assert!(field(scope, "abort")?.boolean()?);
            assert_eq!(field(scope, "id")?.unsigned_integer()?, prior + 1);
        } else {
            if let Some(prefix) = binding
                && !child
                && emitted == 0
            {
                assert_eq!(&*published.try_recv().unwrap(), prefix);
            }
            let cap = if drain || (drain_latest && overflow > 0) {
                drain = false;
                overflow
            } else if preempt {
                overflow + 1
            } else {
                8
            };
            assert_eq!(count, cap.min(budget - emitted));
            let scope = field(job, "mtp_generation")?;
            assert_eq!(field(scope, "begin")?.boolean()?, emitted == 0);
            for (name, n) in [
                ("id", prior + 1),
                ("total_budget", budget as u64),
                ("pending", overflow as u64),
                ("committed", (emitted + overflow) as u64),
                ("remaining", (budget - emitted) as u64),
                ("remaining_compute", (budget - emitted - overflow) as u64),
            ] {
                assert_eq!(field(scope, name)?.unsigned_integer()?, n, "{name}");
            }
            assert_eq!(field(scope, "emitted")?.unsigned_integer()?, emitted as u64);
            if emitted > 0 {
                let ctrl = field(scope, "stage_a_controller")?;
                assert_eq!(
                    field(ctrl, "consecutive_ordinary_steps")?.unsigned_integer()?,
                    u64::from(slot)
                );
            }
        }
        let mut tokens = Vec::new();
        for (i, &id) in output[emitted..emitted + count].iter().enumerate() {
            if speculative {
                // Commit four IDs together. Deliver one now and drain the
                // remaining three before the next round, including at EOF.
                if overflow == 0 {
                    assert_eq!(i + 1, count);
                    let base = committed;
                    committed += 4;
                    rounds += 1;
                    overflow = 4;
                    let next_carry = committed < (prompt.len() + budget) as u64;
                    event(&Json::new_object([
                        ("event", Json::from("mtp_round")),
                        ("count", Json::integer(4)),
                        ("proposed", Json::integer(3)),
                        ("accepted", Json::integer(3)),
                        ("base", Json::integer(base)),
                        ("committed_prefix", Json::integer(committed)),
                        ("lookahead_anchor", Json::Bool(true)),
                        ("used_carried_anchor", Json::Bool(carry)),
                        ("pending_anchor", Json::Bool(next_carry)),
                    ]))?;
                    carry = next_carry;
                }
                overflow -= 1;
            } else {
                committed += 1;
            }
            let token = Json::integer(u64::from(id));
            event(&Json::new_object([
                ("event", Json::from("token")),
                ("id", token.clone()),
                ("entropy_words", Json::integer(0)),
                ("committed_prefix", Json::integer(committed)),
                ("round_committed_prefix", Json::integer(committed)),
                ("token_prefix", Json::integer(committed - overflow as u64)),
            ]))?;
            tokens.push(token);
        }
        emitted += count;
        // The transport checks deadline and disconnect through the same
        // sink. Cancel after compute but before publishing the packet.
        cancelled
            .set(interrupt_prefill || (interrupt && emitted == if speculative { 9 } else { 16 }));
        let active = count > 0 && emitted < budget;
        let stop_id = terminal.filter(|_| emitted == budget);
        let remaining = if active { (budget - emitted) as u64 } else { 0 };
        let frontier = if active { emitted as u64 } else { 0 };
        let generation = Json::new_object([
            ("id", Json::integer(prior + u64::from(!prefill))),
            ("active", Json::Bool(active)),
            ("pending", Json::Bool(carry)),
            ("remaining", Json::integer(remaining)),
            ("committed", Json::integer(frontier + overflow as u64)),
            ("emitted", Json::integer(frontier)),
            ("overflow", Json::integer(overflow as u64)),
            (
                "remaining_compute",
                Json::integer(remaining - overflow as u64),
            ),
            (
                "total_budget",
                Json::integer(if prefill { 0 } else { budget as u64 }),
            ),
            (
                "stage_a_controller",
                Json::new_object([("consecutive_ordinary_steps", Json::integer(u64::from(slot)))]),
            ),
        ]);
        let sampling = Json::new_object([
            ("valid", Json::Bool(true)),
            ("seed", Json::integer(seed)),
            ("temperature", Json::integer(0)),
            ("top_k", Json::integer(0)),
            ("top_p", Json::integer(1)),
            ("min_p", Json::integer(0)),
            ("entropy_prefix", Json::integer(committed)),
            ("entropy_words", Json::integer(0)),
        ]);
        let mut fields = ready.object()?.clone();
        for (key, value) in [
            ("event", Json::from("done")),
            (
                "status",
                Json::from(if count == 0 {
                    "prefilled"
                } else if stop_id.is_some() {
                    "stopped"
                } else {
                    "length"
                }),
            ),
            (
                "stop_id",
                stop_id.map_or(Json::Null, |id| Json::integer(u64::from(id))),
            ),
            ("sampling", sampling),
            ("committed_prefix", Json::integer(committed)),
            (
                "continuation_allowed",
                Json::Bool(stop_id.is_none() && (!prefill || final_input)),
            ),
            ("generated_ids", Json::Array(tokens)),
            (
                "native_mtp_prime_calls",
                Json::integer(prior_primes + committed - inherited as u64),
            ),
            ("native_mtp_rounds", Json::integer(rounds)),
            ("native_mtp_proposed", Json::integer(rounds * 3)),
            ("native_mtp_accepted", Json::integer(rounds * 3)),
            ("native_mtp_head_calls", Json::integer(rounds * 3)),
            (
                "native_mtp_carried_anchors",
                Json::integer(rounds.saturating_sub(1)),
            ),
            (
                "native_mtp_priming_batch_submits",
                Json::integer(input_batches as u64),
            ),
            ("native_mtp_generation", generation),
        ] {
            fields.retain(|(k, _)| k != key.as_bytes());
            fields.push((key.as_bytes().to_vec(), value));
        }
        if child && prefill && input_batches == 1 {
            for (name, value) in [
                ("live_inherited", inherited as u64),
                ("live_target_copy_bytes", 1024),
                ("live_draft_copy_bytes", 512),
                ("checkpoint_restored_tokens", 0),
                ("replayed_input_tokens", inputs.len() as u64),
            ] {
                fields.push((name.as_bytes().to_vec(), Json::integer(value)));
            }
        }
        if prefill && page.is_some() {
            fields.push((b"logits_available".to_vec(), Json::Bool(final_input)));
            if input_batches > 1 || restored == 0 {
                fields.push((b"checkpoint_restored_tokens".to_vec(), Json::integer(0)));
                fields.push((
                    b"replayed_input_tokens".to_vec(),
                    Json::integer(inputs.len() as u64),
                ));
            }
        }
        if prefill && restored != 0 && input_batches == 1 {
            assert_eq!(final_input, page.is_none());
            assert!(field(job, "reset")?.boolean()?);
            assert_eq!(inputs.len() as u64, restored);
            for (key, value) in [
                ("checkpoint_reuse", Json::from("restored")),
                ("checkpoint_ssd_restored", Json::Bool(false)),
                ("checkpoint_restored_tokens", Json::integer(restored)),
                ("replayed_input_tokens", Json::integer(0)),
            ] {
                fields.retain(|(k, _)| k != key.as_bytes());
                fields.push((key.as_bytes().to_vec(), value));
            }
        }
        Ok(Json::Object(fields))
    };
    let mut send = |chunk: &Json| -> Result<()> {
        assert_eq!(field(chunk, "id")?.string()?, response_id.as_bytes());
        let choice = &field(chunk, "choices")?.array()?[0];
        if let Some(content) = field(choice, "delta")?.find("content")? {
            let bytes = content.string()?;
            assert!(std::str::from_utf8(bytes).is_ok());
            visible.extend_from_slice(bytes);
            visible_len.set(visible.len());
        }
        choices.push(choice.clone());
        Ok(())
    };
    let result = session.complete(
        &request,
        response_id.as_bytes(),
        &mut target,
        &mut ServeSink {
            chunk: Some(&mut send),
            cancelled: &mut || cancelled.get(),
            new_seed: &mut || panic!("explicit seed"),
            prefix_trace: None,
        },
    );
    assert!(published.try_recv().is_err());
    assert!(session.live_binding.is_none());
    assert!(session.live_latest_interest.is_none());
    assert_eq!(
        session.live_completed_ids(),
        (latest.is_some() && !partial && !interrupt).then_some(session.committed.as_slice())
    );
    assert_eq!(
        session.phase_stamps().live_prompt_cut,
        (!interrupt_prefill).then_some(cut as u32)
    );
    assert_eq!(
        session.mtp_generation_id,
        prior + u64::from(!interrupt_prefill)
    );
    assert_eq!(
        input_batches,
        if interrupt_prefill { 1 } else { chunks.len() }
    );
    let input_commands = input_batches + usize::from(preempt);
    assert!(!drain);
    if interrupt {
        assert_eq!(
            result.unwrap_err().to_string(),
            "request cancelled or deadline expired"
        );
        if interrupt_prefill {
            assert_eq!(commands.len(), input_commands);
            assert!(visible.is_empty());
        } else {
            assert_eq!(
                commands.len(),
                input_commands + if speculative { 3 } else { 2 }
            );
            assert_eq!(visible, answer[..if speculative { 5 } else { 7 }]);
        }
        assert!(session.mtp_resync && !session.reusable && session.committed.is_empty());
        assert!(session.mtp_stage_a_controller.is_none());
    } else {
        let done = result.unwrap();
        let usage = field(&done, "usage").unwrap();
        let details = field(usage, "prompt_tokens_details").unwrap();
        assert_eq!(
            field(details, "cached_tokens")
                .unwrap()
                .unsigned_integer()
                .unwrap(),
            restored + inherited as u64
        );
        let telemetry = session.last_req_telemetry.unwrap();
        assert_eq!(telemetry.restored_tokens, restored);
        assert_eq!(
            telemetry.replayed_tokens,
            (prompt.len() - inherited) as u64 - restored
        );
        let terminal_reply = session.apply_request_telemetry(&session.mtp_previous);
        for (name, value) in [
            ("live_inherited", inherited as u64),
            ("live_target_copy_bytes", 1024),
            ("live_draft_copy_bytes", 512),
        ] {
            assert_eq!(
                terminal_reply.find(name).unwrap(),
                child.then(|| Json::integer(value)).as_ref()
            );
        }
        assert_eq!(telemetry.reuse, (restored != 0).then_some("restored"));
        assert!(!telemetry.ssd_restored);
        let choice = &field(&done, "choices").unwrap().array().unwrap()[0];
        let message = field(choice, "message").unwrap();
        let content = &answer[..64 - usize::from(partial || terminal.is_some())];
        assert_eq!(
            field(message, "content").unwrap().string().unwrap(),
            content
        );
        assert_eq!(visible, if stream { content } else { &[] });
        // Thirteen four-token commits leave more than eight compute tokens.
        // Lane 2 publishes seven overflows, including one in the late window.
        assert_eq!(probes, if speculative && !drain_latest { 13 } else { 0 });
        let packets = if drain_latest {
            // Byte 8 is inside a Euro sign. The final two nonterminal
            // points are inside the protected tail, still on the same grid.
            assert_eq!(
                publications,
                [4, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60]
            );
            32
        } else if speculative && slot == 2 {
            24
        } else if speculative {
            17
        } else if preempt {
            64
        } else {
            8
        };
        assert_eq!(
            commands.len(),
            input_commands + packets + usize::from(slot == 1)
        );
        assert_eq!(session.phase_stamps().output_packets, packets as u64);
        assert_eq!(rounds, if speculative { 16 } else { 0 });
        assert_eq!(
            session.phase_stamps().circuit_breaker,
            (slot == 1).then_some("tail_repetition")
        );
        assert_eq!(session.seed, seed);
        assert_eq!(session.reusable, !preempt);
        assert!(!session.mtp_resync);
        assert_eq!(session.mtp_pending, 0);
        prompt.extend(output);
        assert_eq!(session.committed, prompt);
        if latest.is_some() {
            session.set_live_prompt_retention(false);
            assert!(session.live_completed_ids().is_none());
        }
    }
    Trace {
        commands,
        choices,
        committed: session.committed,
        generation: session.mtp_previous,
    }
}

#[test]
fn latest_drains_without_recutting_rounds_or_changing_streamed_content() {
    let prefix = ids(&[b'D'; 1022]);
    for qwen4 in [true, false] {
        let run = |latest, interrupt| {
            let input = PrefillFixture {
                binding: Some(&prefix),
                latest,
                ..Default::default()
            };
            run_fixture(3, qwen4, interrupt, true, input, || {})
        };
        let prompt = run(None, false);
        let idle = run(Some(LatestCase::Idle), false);
        assert_eq!(idle.commands, prompt.commands);
        let streaming = run(Some(LatestCase::Streaming), false);
        assert_eq!(streaming.choices, prompt.choices);
        assert_eq!(streaming.committed, prompt.committed);
        assert_eq!(streaming.generation, idle.generation);
        for stop in [1, 2] {
            let buffered = run(Some(LatestCase::Buffered(stop)), false);
            assert!(buffered.choices.is_empty());
            assert_eq!(buffered.committed.last(), Some(&stop));
        }
        run(Some(LatestCase::PartialUtf8), false);
        run(Some(LatestCase::Streaming), true);
    }
}

#[test]
fn latest_publication_rejects_malformed_replies_events_and_cancellation() {
    let cancelled = Cell::new(false);
    let mut sink = ServeSink {
        chunk: None,
        cancelled: &mut || cancelled.get(),
        new_seed: &mut || panic!("latest publication cannot consume a seed"),
        prefix_trace: None,
    };
    for bytes in [
        br#"{"sealed":true,"extra":false}"#.as_slice(),
        br#"{"sealed":1}"#,
        br#"{"event":"done"}"#,
        br#"null"#,
    ] {
        let mut target = |_: &Json, _: TokenCallback<'_>| -> Result<Json> {
            Ok(tokspur_json::parse_json(bytes)?)
        };
        assert!(live_publish_latest(&mut target, &mut sink, &[4, 5]).is_err());
    }
    let mut unsolicited = |_: &Json, event: TokenCallback<'_>| -> Result<Json> {
        assert!(event(&Json::new_object([("event", Json::from("token"))])).is_err());
        Ok(Json::new_object([("sealed", Json::Bool(true))]))
    };
    assert!(live_publish_latest(&mut unsolicited, &mut sink, &[4, 5]).is_err());
    let mut target = |_: &Json, _: TokenCallback<'_>| -> Result<Json> {
        cancelled.set(true);
        Ok(Json::new_object([("sealed", Json::Bool(true))]))
    };
    let err = live_publish_latest(&mut target, &mut sink, &[4, 5]).unwrap_err();
    assert_eq!(err.to_string(), "request cancelled or deadline expired");
}

#[test]
fn live_publication_probe_rejects_malformed_events_and_cancellation() {
    let cancelled = Cell::new(false);
    let mut sink = ServeSink {
        chunk: None,
        cancelled: &mut || cancelled.get(),
        new_seed: &mut || panic!("publication cannot consume a seed"),
        prefix_trace: None,
    };
    for bytes in [
        br#"{"drain":true,"extra":false}"#.as_slice(),
        br#"{"drain":1}"#,
        br#"{"event":"done"}"#,
        br#"null"#,
    ] {
        let mut target = |_: &Json, _: TokenCallback<'_>| -> Result<Json> {
            Ok(tokspur_json::parse_json(bytes)?)
        };
        assert!(live_publication_probe(&mut target, &mut sink, 12).is_err());
    }
    let mut unsolicited = |_: &Json, event: TokenCallback<'_>| -> Result<Json> {
        assert!(event(&Json::new_object([("event", Json::from("token"))])).is_err());
        Ok(Json::new_object([("drain", Json::Bool(true))]))
    };
    assert!(live_publication_probe(&mut unsolicited, &mut sink, 12).is_err());
    let mut target = |_: &Json, _: TokenCallback<'_>| -> Result<Json> {
        cancelled.set(true);
        Ok(Json::new_object([("drain", Json::Bool(true))]))
    };
    let err = live_publication_probe(&mut target, &mut sink, 12).unwrap_err();
    assert_eq!(err.to_string(), "request cancelled or deadline expired");
    let mut unexpected = |_: &Json, _: TokenCallback<'_>| -> Result<Json> {
        panic!("cancelled stream queried live dispatcher")
    };
    assert!(live_publication_probe(&mut unexpected, &mut sink, 12).is_err());
}

// A cancelled background stream committed a packet that never reached
// the session. The worker then acknowledged abort, clearing its carry.
fn drained_background() -> Json {
    let mut fields = live_ready().object().unwrap().clone();
    for (key, value) in [
        ("event", Json::from("done")),
        ("status", Json::from("prefilled")),
        ("committed_prefix", Json::integer(17)),
        ("native_mtp_prime_calls", Json::integer(17)),
        ("continuation_allowed", Json::Bool(false)),
        ("generated_ids", Json::Array(Vec::new())),
        ("native_mtp_generation", tokspur_json::parse_json(
            br#"{"id":8,"active":false,"pending":false,"remaining":0,"overflow":0,"remaining_compute":0}"#,
        ).unwrap()),
    ] {
        fields.retain(|(name, _)| name != key.as_bytes());
        fields.push((key.as_bytes().to_vec(), value));
    }
    Json::Object(fields)
}

#[test]
fn cancelled_background_lane_accepts_a_fresh_child_after_worker_drain() {
    let prefix = vec![MERGED; 1022];
    let drained = drained_background();
    for qwen4 in [false, true] {
        let fresh = run_bound_lane(2, qwen4, false, true, Some(&prefix), None, || {});
        let recovered = run_bound_lane(2, qwen4, false, true, Some(&prefix), Some(&drained), || {});
        assert_eq!(recovered.choices, fresh.choices);
        assert_eq!(recovered.committed, fresh.committed);
    }
}

#[test]
fn reconciliation_requires_the_exact_ready_or_a_drained_generation() {
    let ready = live_ready();
    let mut session = ServeSession::new(
        parked_reasoning_codec(),
        SessionOptions {
            mtp_ready: ready.clone(),
            ..SessionOptions::default()
        },
    )
    .unwrap();
    assert!(session.reconcile_live_lane(&ready).is_err());
    session.set_live_forks(true);
    session.set_live_preemption(true);
    session.mtp_generation_id = 19;
    session.reusable = true;
    session.committed.push(MERGED);
    session.reconcile_live_lane(&ready).unwrap();
    assert!(session.committed.is_empty() && !session.reusable && !session.mtp_resync);
    assert_eq!(session.mtp_generation_id, 0);
    for (name, value) in [
        ("active", Json::Bool(true)),
        ("pending", Json::Bool(true)),
        ("remaining", Json::integer(1)),
        ("overflow", Json::integer(1)),
        ("remaining_compute", Json::integer(1)),
    ] {
        let mut reply = drained_background();
        if let Json::Object(fields) = &mut reply {
            for (key, generation) in fields {
                if key.as_slice() == b"native_mtp_generation"
                    && let Json::Object(meta) = generation
                {
                    meta.retain(|(key, _)| key != name.as_bytes());
                    meta.push((name.as_bytes().to_vec(), value.clone()));
                }
            }
        }
        assert!(session.reconcile_live_lane(&reply).is_err());
        assert!(session.mtp_resync && !session.reusable);
        assert_eq!(session.mtp_previous, ready);
        assert_eq!(session.mtp_generation_id, 0);
    }
    assert!(session.reconcile_live_lane(&Json::Null).is_err());
    assert!(session.reconcile_live_lane(&parked_mtp_ready()).is_err());
}

#[test]
fn live_prompt_forks_bind_exact_history_and_submit_only_the_suffix() {
    let prefix = vec![MERGED; 1022];
    for qwen4 in [false, true] {
        let parent = run_bound_lane(3, qwen4, false, true, Some(&prefix), None, || {});
        let child = run_bound_lane(2, qwen4, false, true, Some(&prefix), None, || {});
        assert_eq!(
            parent.committed[..prefix.len()],
            child.committed[..prefix.len()]
        );
        // A cancelled prefill must never publish its bound handle.
        run_bound_lane(3, qwen4, true, true, Some(&prefix), None, || {});
    }
}

#[test]
fn ordinary_page_restore_credits_only_the_first_packet_and_keeps_stream_identity() {
    for qwen4 in [true, false] {
        let run = |hit, cancelled| {
            let fixture = PrefillFixture {
                page: Some(hit),
                ..Default::default()
            };
            run_fixture(0, qwen4, cancelled, true, fixture, || {})
        };
        let cold = run(false, false);
        let warm = run(true, false);
        assert_eq!(warm, cold);
        // Discard the first reset before publishing it, with no suffix sent.
        let stopped = run(true, true);
        assert!(stopped.committed.is_empty());
        assert_eq!(stopped.commands.len(), 2);
    }
}

#[test]
fn live_stream_packet_isolation() {
    for qwen4 in [true, false] {
        let solo: Vec<_> = (0..8)
            .map(|slot| run_lane(slot, qwen4, false, false, || {}))
            .collect();
        run_lane(3, qwen4, true, true, || {});
        for (count, preempt) in [(2, false), (4, false), (8, false), (4, true)] {
            let cancelled = run_lane(0, qwen4, true, preempt, || {});
            for interrupt in [false, true] {
                let mut gates = Vec::new();
                let mut workers = Vec::new();
                for slot in 0..count {
                    let (grant, permit) = mpsc::sync_channel(0);
                    let (ready, packet) = mpsc::channel();
                    gates.push((grant, packet));
                    workers.push(std::thread::spawn(move || {
                        run_lane(slot, qwen4, interrupt && slot == 0, preempt, || {
                            ready.send(()).unwrap();
                            permit.recv().unwrap();
                        })
                    }));
                }
                // Wait until each lane is suspended. Skip a lane as soon as
                // its completion exits and its sender drops.
                for (_, packet) in &gates {
                    packet.recv().unwrap();
                }
                while !gates.is_empty() {
                    gates.retain(|(grant, packet)| {
                        grant.send(()).unwrap();
                        packet.recv().is_ok()
                    });
                }
                for (slot, worker) in workers.into_iter().enumerate() {
                    let trace = worker.join().unwrap();
                    if interrupt && slot == 0 {
                        assert_eq!(trace, cancelled);
                    } else if preempt {
                        // The V2 publication schedule changes. The SSE deltas
                        // and IDs must still be exactly the ordinary solo run.
                        assert_eq!(trace.choices, solo[slot].choices);
                        assert_eq!(trace.committed, solo[slot].committed);
                        assert_eq!(trace, run_lane(slot as u8, qwen4, false, true, || {}));
                    } else {
                        assert_eq!(trace, solo[slot]);
                    }
                }
            }
        }
    }
}

#[test]
fn live_preemption_starts_a_fresh_slot_with_exact_long_prompt() {
    let input = tokspur_json::parse_json(
        br#"{"model":"tokspur","max_tokens":1,"enable_thinking":false,"messages":[{"role":"user","content":"test"}]}"#,
    ).unwrap();
    let mut text = parked_reasoning_codec();
    let mut prompt = ids(&[b'a'; 620]);
    prompt.push(text.admission.im_start);
    let header = generation_prompt_segments(false, false).concat();
    prompt.extend(ids(header.strip_prefix(b"<|im_start|>").unwrap()));
    let expected = prompt.clone();
    text.encode = Box::new(move |_| Ok(prompt.clone()));
    let mut session = ServeSession::new(
        text,
        SessionOptions {
            mtp_ready: live_ready(),
            lane_parking: true,
            qwen4: false,
            ..SessionOptions::default()
        },
    )
    .unwrap();
    session.set_live_forks(true);
    session.reusable = true;
    session.seed = 42;
    session.sampling = sampling_policy_bytes(None, "0");
    session.committed.extend_from_slice(&expected[..600]);
    session.set_live_preemption(true);
    assert!(!session.can_park());
    assert_eq!(session.live_prompt_cut(&expected).unwrap(), Some(620));
    session.overlap_prefill = true;
    assert!(session.live_prompt_cut(&expected).is_err());
    session.overlap_prefill = false;
    if let Json::Object(fields) = &mut session.mtp_ready {
        fields.retain(|(key, _)| key != b"live_prefill_plan_v2");
        fields.push((b"live_prefill_plan_v1".to_vec(), Json::Bool(true)));
    }
    assert!(session.live_prompt_cut(&expected).is_err());
    session.mtp_ready = live_ready();
    let mut target = |job: &Json, _: TokenCallback<'_>| -> Result<Json> {
        if job.find("live_prefill_plan")?.is_some() {
            return Ok(plan_reply(0, expected.len(), &[512, expected.len() - 512]));
        }
        assert!(field(job, "reset")?.boolean()?);
        assert_eq!(field(job, "seed")?.unsigned_integer()?, 99);
        assert!(job.find("lane_inherit_seed")?.is_none());
        assert!(job.find("retry_prompt")?.is_none());
        assert_eq!(field(job, "tokens")?.array()?.len(), 512);
        let all = field(job, "lane_prompt")?.array()?;
        assert_eq!(all.len(), expected.len());
        for (actual, &id) in all.iter().zip(&expected) {
            assert_eq!(actual.unsigned_integer()?, u64::from(id));
        }
        Err(AdmissionError::Refused("observed reset").into())
    };
    let err = session
        .complete(
            &input,
            b"reset",
            &mut target,
            &mut ServeSink {
                chunk: None,
                cancelled: &mut || false,
                new_seed: &mut || 99,
                prefix_trace: None,
            },
        )
        .unwrap_err();
    assert_eq!(err.to_string(), "observed reset");
}

#[test]
fn live_prefill_plan_validates_the_whole_reply_before_any_input() {
    let cancelled = Cell::new(false);
    let mut sink = ServeSink {
        chunk: None,
        cancelled: &mut || cancelled.get(),
        new_seed: &mut || panic!("planning cannot consume a seed"),
        prefix_trace: None,
    };
    let mut ask = |length: usize, reply: Json| {
        let mut target = |job: &Json, _: TokenCallback<'_>| -> Result<Json> {
            assert_eq!(field(job, "live_prefill_plan")?.array()?.len(), length);
            assert!(!field(job, "retain_live_prompt")?.boolean()?);
            Ok(reply.clone())
        };
        live_prefill_plan(
            &mut target,
            &mut sink,
            &vec![7; length],
            8192,
            false,
            None,
            None,
        )
    };
    for (length, chunks) in [
        (1, vec![1]),
        (2290, vec![2048, 242]),
        (8193, vec![4096, 3584, 512, 1]),
        (32766, vec![4096, 4096, 4096, 4096, 4096, 4096, 4096, 4094]),
    ] {
        assert_eq!(
            ask(length, plan_reply(3, length, &chunks))
                .unwrap()
                .chunks
                .as_slice(),
            chunks
        );
    }
    for (length, reply) in [
        (0, plan_reply(0, 0, &[])),
        (32767, plan_reply(0, 32767, &[8192, 8192, 8192, 8191])),
        (4, plan_reply(4, 4, &[4])),
        (4, plan_reply(0, 5, &[4])),
        (4, plan_reply(0, 4, &[])),
        (4, plan_reply(0, 4, &[0, 4])),
        (4, plan_reply(0, 4, &[4, 1])),
        (4, plan_reply(0, 4, &[3])),
        (4, plan_reply(0, 4, &[usize::MAX])),
        (8193, plan_reply(0, 8193, &[4096, 4097])),
        (4, plan_with_restore(0, 4, &[4], 3)),
        (4, plan_with_restore(0, 4, &[2, 2], 4)),
        (8193, plan_with_restore(0, 8193, &[8192, 1], 8193)),
    ] {
        assert!(ask(length, reply).is_err());
    }
    for reply in [
        br#"{"event":"done","length":1,"slot":0,"chunks":[1],"restored":0}"#.as_slice(),
        br#"{"event":"live_prefill_plan","length":1,"slot":0,"chunks":[1],"restored":0,"tokens":[]}"#,
        br#"{"event":"live_prefill_plan","length":1,"slot":0,"chunks":["1"],"restored":0}"#,
        br#"{"event":"live_prefill_plan","length":1,"slot":0,"chunks":[1]}"#,
    ] {
        assert!(ask(1, tokspur_json::parse_json(reply).unwrap()).is_err());
    }
    let mut unsolicited = |_: &Json, event: TokenCallback<'_>| -> Result<Json> {
        assert!(event(&Json::new_object([("event", Json::from("token"))])).is_err());
        Ok(plan_reply(0, 1, &[1]))
    };
    assert!(live_prefill_plan(&mut unsolicited, &mut sink, &[7], 8192, false, None, None).is_err());
    let mut exact =
        |_: &Json, _: TokenCallback<'_>| -> Result<Json> { Ok(plan_with_restore(0, 1, &[1], 1)) };
    assert!(live_prefill_plan(&mut exact, &mut sink, &[7], 8192, true, None, None).is_err());
    // Even a valid plan must not be consumed after the client disconnects.
    let mut target = |_: &Json, _: TokenCallback<'_>| -> Result<Json> {
        cancelled.set(true);
        Ok(plan_reply(0, 1, &[1]))
    };
    let err = live_prefill_plan(&mut target, &mut sink, &[7], 8192, false, None, None).unwrap_err();
    assert_eq!(err.to_string(), "request cancelled or deadline expired");
}

#[test]
fn partial_plan_requires_a_complete_aligned_reset_before_the_header() {
    let mut sink = ServeSink {
        chunk: None,
        cancelled: &mut || false,
        new_seed: &mut || panic!("planning cannot consume a seed"),
        prefix_trace: None,
    };
    let mut ask = |cut, retain, restored, chunks: &[usize]| {
        let mut target = |_: &Json, _: TokenCallback<'_>| -> Result<Json> {
            Ok(plan_with_restore(0, 8194, chunks, restored))
        };
        live_prefill_plan(&mut target, &mut sink, &[7; 8194], 8192, retain, None, cut)
    };
    let valid = &[4096_usize, 4096, 2];
    assert_eq!(ask(Some(8190), false, 4096, valid).unwrap().restored, 4096);
    assert_eq!(
        ask(Some(8192), false, 8192, &[8192, 2]).unwrap().restored,
        8192
    );
    assert!(ask(None, false, 4096, valid).is_err());
    assert!(ask(Some(8190), true, 4096, valid).is_err());
    assert!(ask(Some(4095), false, 4096, valid).is_err());
    for (restored, chunks) in [
        (1536, [1536, 6656, 2]),
        (2049, [2049, 6143, 2]),
        (2048, [4096, 4096, 2]),
        (4096, [4096, 4097, 1]),
        (4096, [4096, 4096, 1]),
    ] {
        assert!(ask(Some(8190), false, restored, &chunks).is_err());
    }
}

#[test]
fn live_restore_evidence_must_match_the_negotiated_reset() {
    let hit = Json::new_object([("checkpoint_reuse", Json::from("restored"))]);
    assert!(check_live_restore(&hit, 2048, 2048, 0).is_ok());
    for (planned, restored, lane_prefix) in [
        (2048, 1536, 0),
        (2048, 0, 0),
        (0, 2048, 0),
        (0, 0, 0),
        (2048, 2048, 2048),
    ] {
        assert!(check_live_restore(&hit, planned, restored, lane_prefix).is_err());
    }
    for invalid in [
        r#"{}"#,
        r#"{"checkpoint_reuse":"cold_miss"}"#,
        r#"{"checkpoint_reuse":"ssd_restored"}"#,
        r#"{"checkpoint_reuse":"restored","checkpoint_ssd_restored":true}"#,
        r#"{"checkpoint_reuse":"restored","checkpoint_ssd_restored":0}"#,
    ] {
        let done = tokspur_json::parse_json(invalid.as_bytes()).unwrap();
        assert!(check_live_restore(&done, 2048, 2048, 0).is_err());
    }
}
