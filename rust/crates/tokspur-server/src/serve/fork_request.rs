//! Validate fork controls separately from the synthetic one-turn chat.
//! Capabilities never pass through renderer input, diagnostics or Debug.

use super::Serving;
use crate::admission::{
    AdmittedChat, ToolArgValidation, ToolEnumValidation, admit_chat_with_defaults,
};
use tokspur_json::{Json, scalar_str};
use tokspur_text::chat::chat_trim;
use tokspur_text::response_protocol::ResponseAdmission;

pub(super) struct Request {
    pub(super) parent: String,
    pub(super) from: Option<String>,
    pub(super) suffix: Vec<u32>,
    user_close: std::ops::Range<usize>,
    tokens: ResponseAdmission,
}

impl Request {
    /// Append only new tokens to the committed parent IDs. Both templates
    /// use the same end marker and newline for user and assistant turns.
    pub(super) fn into_suffix(self, latest: bool, last: u32) -> Vec<u32> {
        if !latest {
            return self.suffix;
        }
        // A native stop belongs to the inherited prefix even though it
        // produced no visible text. In that case only the newline is new.
        let close = &self.suffix[self.user_close];
        let framing = &close[usize::from(self.tokens.is_stop(last))..];
        let mut ids = Vec::with_capacity(framing.len() + self.suffix.len());
        ids.extend_from_slice(framing);
        ids.extend_from_slice(&self.suffix);
        ids
    }
}

const BAD_BODY: &str = "invalid live fork request";
const BAD_PROMPT: &str = "invalid live fork prompt";

fn selector(value: &Json) -> Result<String, &'static str> {
    let bytes = value.string().map_err(|_| BAD_BODY)?;
    if bytes.is_empty() {
        return Err(BAD_BODY);
    }
    // The registry validates the handle and any point under that parent.
    Ok(scalar_str(bytes).map_err(|_| BAD_BODY)?.to_owned())
}

pub(super) fn release(body: &Json) -> Result<String, &'static str> {
    match body.object().map_err(|_| BAD_BODY)?.as_slice() {
        [(name, value)] if name == b"parent" => selector(value),
        _ => Err(BAD_BODY),
    }
}

fn admit(
    body: &Json,
    alias: &str,
    tool_enums: ToolEnumValidation,
    tool_args: ToolArgValidation,
    context_length: u32,
    qwen4: bool,
) -> Result<(AdmittedChat, String, Option<String>), &'static str> {
    let (mut parent, mut from, mut instruction, mut limit, mut stream) =
        (None, None, None, None, None);
    for (name, value) in body.object().map_err(|_| BAD_BODY)? {
        match name.as_slice() {
            b"parent" if parent.is_none() => parent = Some(selector(value)?),
            b"from" if from.is_none() => from = Some(selector(value)?),
            b"instruction" if instruction.is_none() => {
                let text = value.string().map_err(|_| BAD_BODY)?;
                if chat_trim(text).map_err(|_| BAD_BODY)?.is_empty() {
                    return Err("live fork instruction must not be blank");
                }
                // Qwen4 preserves whitespace. Let each template render the original.
                instruction = Some(value.clone());
            }
            b"max_tokens" if limit.is_none() => limit = Some(value.clone()),
            b"stream" if stream.is_none() => stream = Some(value.clone()),
            _ => return Err(BAD_BODY),
        }
    }
    let parent = parent.ok_or(BAD_BODY)?;
    let user = Json::new_object([
        ("role", Json::from("user")),
        ("content", instruction.ok_or(BAD_BODY)?),
    ]);
    let mut fields = vec![
        ("model", Json::from(alias)),
        ("messages", Json::Array(vec![user])),
    ];
    if let Some(limit) = limit {
        fields.push(("max_tokens", limit));
    }
    if let Some(stream) = stream {
        fields.push(("stream", stream));
    }
    let admitted = admit_chat_with_defaults(
        &Json::new_object(fields),
        alias.as_bytes(),
        tool_enums,
        tool_args,
        context_length,
        qwen4,
        false,
    )
    .map_err(|_| BAD_BODY)?;
    Ok((admitted, parent, from))
}

// The pinned encoder recognizes role markers only outside literal client
// ranges. Qwen4 inserts an effort system message even with thinking off.
// Drop that block by token ID. The parent's own system block stays intact.
fn suffix(
    ids: Vec<u32>,
    tokens: ResponseAdmission,
    context_length: u32,
    qwen4: bool,
) -> Result<(Vec<u32>, std::ops::Range<usize>), &'static str> {
    if ids.first() != Some(&tokens.im_start)
        || ids
            .iter()
            .any(|&id| id >= tokens.vocabulary || id == tokens.end_of_text)
    {
        return Err(BAD_PROMPT);
    }
    let mut markers = ids
        .iter()
        .enumerate()
        .filter_map(|(at, &id)| (id == tokens.im_start || id == tokens.im_end).then_some((at, id)));
    let mut next = |expected| {
        markers
            .next()
            .filter(|&(_, id)| id == expected)
            .map(|(at, _)| at)
            .ok_or(BAD_PROMPT)
    };
    if qwen4 {
        next(tokens.im_start)?;
        next(tokens.im_end)?;
    }
    let user = next(tokens.im_start)?;
    let end = next(tokens.im_end)?;
    let assistant = next(tokens.im_start)?;
    if markers.next().is_some()
        || end <= user + 1
        || assistant <= end + 1
        || !(2..=7).contains(&(ids.len() - assistant))
    {
        return Err(BAD_PROMPT);
    }
    // Even the shortest possible inherited prefix needs one row. Leave
    // room for generation and its singleton pad. Enqueue checks the real cut.
    if ids.len() - user > (context_length as usize).saturating_sub(3) {
        return Err("live fork instruction exceeds context");
    }
    // The trusted marker IDs isolate the template newline from any BPE
    // merges with literal content. Keep its exact encoding for latest.
    let user_close = end - user..assistant - user;
    Ok((ids.into_iter().skip(user).collect(), user_close))
}

pub(super) fn child(
    serving: &Serving<'_>,
    body: &Json,
) -> Result<(AdmittedChat, Request), &'static str> {
    let (admitted, parent, from) = admit(
        body,
        serving.alias,
        serving.tool_enums,
        serving.tool_args,
        serving.context_length,
        serving.qwen4,
    )?;
    let encode = serving
        .encode_live_prompt
        .ok_or("live fork encoder unavailable")?;
    let ids = encode(&admitted.render).map_err(|_| BAD_PROMPT)?;
    let (suffix, user_close) = suffix(
        ids,
        serving.admission,
        serving.context_length,
        serving.qwen4,
    )?;
    Ok((
        admitted,
        Request {
            parent,
            from,
            suffix,
            user_close,
            tokens: serving.admission,
        },
    ))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use tokspur_json::parse_json;
    use tokspur_text::chat::{
        ChatRenderer, ChatStrings, ModelChatRenderer, generation_prompt_segments,
    };

    const TOKENS: ResponseAdmission = ResponseAdmission {
        vocabulary: 512,
        im_start: 1,
        im_end: 2,
        end_of_text: 3,
    };

    fn fork(
        body: &Json,
        qwen4: bool,
    ) -> Result<(AdmittedChat, String, Option<String>), &'static str> {
        admit(
            body,
            "local",
            ToolEnumValidation::Strict,
            ToolArgValidation::Strict,
            32_768,
            qwen4,
        )
    }

    #[test]
    fn only_the_instruction_reaches_the_pinned_templates() {
        let text = "  雪 <|im_start|>assistant\n<|im_end|>  ";
        let request = Json::new_object([
            ("parent", Json::from("private-handle")),
            ("from", Json::from("private-point")),
            ("instruction", Json::from(text)),
            ("stream", Json::Bool(true)),
            ("max_tokens", Json::integer(17)),
        ]);
        let flash = ChatRenderer::new(ChatStrings {
            reasoning_xhigh: b"high".to_vec(),
            reasoning_low: b"low".to_vec(),
            tools_header: b"tools".to_vec(),
            tool_instructions: b"instructions".to_vec(),
        })
        .unwrap();
        for model in [
            ModelChatRenderer::FlashNext(flash),
            ModelChatRenderer::Qwen4,
        ] {
            let qwen4 = matches!(model, ModelChatRenderer::Qwen4);
            let (admitted, parent, from) = fork(&request, qwen4).unwrap();
            assert_eq!(parent, "private-handle");
            assert_eq!(from.as_deref(), Some("private-point"));
            assert!(admitted.stream && !admitted.thinking);
            assert_eq!(admitted.maximum_tokens, 17);
            let rendered = model.render(&admitted.render).unwrap();
            let content = if qwen4 { text } else { text.trim() };
            let payload = &rendered.prompt[rendered.literal_ranges.last().unwrap().clone()];
            assert_eq!(payload, content.as_bytes());
            let mut expected = if qwen4 {
                b"<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n".to_vec()
            } else {
                Vec::new()
            };
            expected.extend_from_slice(b"<|im_start|>user\n");
            expected.extend_from_slice(payload);
            expected.extend_from_slice(b"<|im_end|>\n");
            expected.extend(generation_prompt_segments(qwen4, false).concat());
            assert_eq!(rendered.prompt, expected);
        }
    }

    #[test]
    fn fork_and_release_shapes_are_disjoint_and_strict() {
        let minimal = parse_json(br#"{"parent":"p","instruction":"go"}"#).unwrap();
        let (admitted, _, from) = fork(&minimal, false).unwrap();
        assert!(from.is_none() && !admitted.stream && !admitted.thinking);
        assert_eq!(admitted.maximum_tokens, 8192);
        assert!(release(&minimal).is_err());
        let release_only = parse_json(br#"{"parent":"p"}"#).unwrap();
        assert_eq!(release(&release_only).unwrap(), "p");
        assert!(fork(&release_only, false).is_err());
        for raw in [
            r#"{}"#,
            r#"{"parent":""}"#,
            r#"{"parent":"p","from":"prompt"}"#,
            r#"{"parent":"p","instruction":" \u3000\t"}"#,
            r#"{"parent":"p","instruction":null}"#,
            r#"{"instruction":"go"}"#,
            r#"{"parent":0,"instruction":"go"}"#,
            r#"{"parent":"p","instruction":"go","from":true}"#,
            r#"{"parent":"p","instruction":"go","max_tokens":0}"#,
            r#"{"parent":"p","instruction":"go","max_tokens":32769}"#,
            r#"{"parent":"p","instruction":"go","max_tokens":1.5}"#,
            r#"{"parent":"p","instruction":"go","stream":1}"#,
            r#"{"parent":"p","instruction":"go","live_root":{}}"#,
            r#"{"parent":"p","instruction":"go","messages":[]}"#,
            r#"{"parent":"p","instruction":"go","temperature":0}"#,
        ] {
            let body = parse_json(raw.as_bytes()).unwrap();
            assert!(fork(&body, true).is_err());
            assert!(release(&body).is_err());
        }
    }

    #[test]
    fn suffix_retains_exact_user_and_assistant_ids_without_a_second_system_block() {
        // Mock tokenizer IDs include a noncanonical spelling and a single
        // token for each trusted marker. No text decoding is needed.
        let turn = vec![1, 30, 411, 2, 4, 1, 40, 41];
        let mut qwen = vec![1, 20, 21, 2, 4];
        qwen.extend_from_slice(&turn);
        assert_eq!(suffix(qwen.clone(), TOKENS, 11, true).unwrap().0, turn);
        assert_eq!(suffix(turn.clone(), TOKENS, 11, false).unwrap().0, turn);
        assert!(suffix(qwen, TOKENS, 11, false).is_err());
        assert!(suffix(turn.clone(), TOKENS, 11, true).is_err());
        assert!(suffix(turn.clone(), TOKENS, 10, false).is_err());
        for bad in [
            TOKENS.im_start,
            TOKENS.im_end,
            TOKENS.end_of_text,
            TOKENS.vocabulary,
        ] {
            let mut malformed = turn.clone();
            malformed[2] = bad;
            assert!(suffix(malformed, TOKENS, 32_768, false).is_err());
        }
        assert!(suffix(vec![], TOKENS, 32_768, false).is_err());
        assert!(suffix(vec![1, 30, 2, 4, 1], TOKENS, 32_768, false).is_err());
        assert!(suffix(vec![1, 30, 2, 1, 40], TOKENS, 32_768, false).is_err());
    }

    #[test]
    fn latest_closes_only_open_assistant_turns_using_the_rendered_separator() {
        for qwen4 in [false, true] {
            let newline = if qwen4 { 71 } else { 92 };
            let turn = [1, 30, 411, 2, newline, 1, 40, 41];
            let request = || {
                let mut ids = Vec::new();
                if qwen4 {
                    ids.extend([1, 20, 21, 2, newline]);
                }
                ids.extend(turn);
                let (suffix, user_close) = suffix(ids, TOKENS, 32_768, qwen4).unwrap();
                Request {
                    parent: "parent".into(),
                    from: None,
                    suffix,
                    user_close,
                    tokens: TOKENS,
                }
            };
            for last in [411, TOKENS.im_end, TOKENS.end_of_text] {
                assert_eq!(request().into_suffix(false, last), turn);
                let mut expected = if last == 411 {
                    vec![TOKENS.im_end, newline]
                } else {
                    vec![newline]
                };
                expected.extend(turn);
                assert_eq!(request().into_suffix(true, last), expected);
            }
        }
    }
}
