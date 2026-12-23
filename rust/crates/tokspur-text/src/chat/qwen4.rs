//! Text chat encoding for Qwen4-35B-A3B.
pub const TOKENIZER_PIN: &str = "2183434168be0cf86faee0bc7c9e16efe45179814f6882c1dd430f16beb9fca3";
pub const TEMPLATE_PIN: &str = "fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f";

use super::{
    Builder, ChatError, OUTPUT_LIMIT, RenderedChat, chat_trim, normalize_arguments, option,
    require, role, safe_name, template_json, whitespace,
};
use tokspur_json::{Json, scalar_str};

fn segment(out: &mut RenderedChat, bytes: &[u8], ordinary: bool) -> Result<(), ChatError> {
    if bytes.is_empty() {
        return Ok(());
    }
    require(
        bytes.len() <= OUTPUT_LIMIT - out.prompt.len(),
        "rendered chat exceeds byte limit",
    )?;
    let start = out.prompt.len();
    out.prompt.extend_from_slice(bytes);
    let end = out.prompt.len();
    out.segments.push((end, ordinary));
    if ordinary {
        out.literal_ranges.push(start..end);
    }
    Ok(())
}

fn content_parts(value: Option<&Json>) -> Result<Vec<&[u8]>, ChatError> {
    match value {
        None | Some(Json::Null) => Ok(Vec::new()),
        Some(Json::String(s)) => Ok(vec![s.as_slice()]),
        Some(Json::Array(parts)) => parts
            .iter()
            .map(|p| {
                if let Json::String(s) = p {
                    return Ok(s.as_slice());
                }
                require(
                    p.find("type")?.map(Json::string).transpose()? == Some(b"text"),
                    "expected text content part",
                )?;
                Ok(p.find("text")?
                    .ok_or(ChatError::Render("missing content text"))?
                    .string()?)
            })
            .collect(),
        _ => Err(ChatError::Render("unexpected text content type")),
    }
}

fn write_content(out: &mut RenderedChat, message: &Json, trim: bool) -> Result<(), ChatError> {
    let mut parts = content_parts(message.find("content")?)?;
    if trim {
        for part in &mut parts {
            *part = scalar_str(part)?
                .trim_start_matches(|c| whitespace(u32::from(c)))
                .as_bytes();
            if !part.is_empty() {
                break;
            }
        }
        for part in parts.iter_mut().rev() {
            *part = scalar_str(part)?
                .trim_end_matches(|c| whitespace(u32::from(c)))
                .as_bytes();
            if !part.is_empty() {
                break;
            }
        }
    }
    for part in parts {
        segment(out, part, true)?;
    }
    Ok(())
}

fn tool_block(out: &mut RenderedChat, tools: &[Json]) -> Result<(), ChatError> {
    segment(out, b"# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n", false)?;
    for tool in tools {
        let normalized;
        let wrapped = if tool.find("type")?.map(Json::string).transpose()? == Some(b"function")
            && tool.find("function")?.is_some()
        {
            tool
        } else {
            normalized = Json::new_object([
                ("type", Json::from("function")),
                ("function", tool.find("function")?.unwrap_or(tool).clone()),
            ]);
            &normalized
        };
        segment(out, &template_json(wrapped)?, true)?;
        segment(out, b"\n", false)?;
    }
    segment(
        out,
        b"</tools>\n\nIf you choose to call a function, use exactly this format:\n",
        false,
    )?;
    segment(out, b"<tool_call>\n", false)?;
    segment(out, b"<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n", true)?;
    segment(out, b"</tool_call>", false)
}

fn tool_call(out: &mut RenderedChat, call: &Json) -> Result<(), ChatError> {
    let function = call.find("function")?.unwrap_or(call);
    let name = function
        .find("name")?
        .ok_or(ChatError::Render("missing function name"))?
        .string()?;
    safe_name(name, true)?;
    let mut body = Builder::new();
    body.add(b"<function=")?;
    body.add(name)?;
    body.add(b">\n")?;
    if let Some(args) = function
        .find("arguments")?
        .filter(|v| !v.is_null() && !matches!(v, Json::String(s) if s.is_empty()))
    {
        for (key, value) in args.object()? {
            safe_name(key, false)?;
            body.add(b"<parameter=")?;
            body.add(key)?;
            body.add(b">\n")?;
            if let Json::String(s) = value {
                body.parameter(s)?;
            } else {
                body.parameter(&template_json(value)?)?;
            }
            body.add(b"\n</parameter>\n")?;
        }
    }
    body.add(b"</function>\n")?;
    segment(out, b"<tool_call>\n", false)?;
    segment(out, &body.finish(), true)?;
    segment(out, b"</tool_call>", false)
}

fn order_results(messages: &mut [Json]) -> Result<(), ChatError> {
    let mut order = std::collections::BTreeMap::new();
    let mut i = 0;
    while i < messages.len() {
        let message = &messages[i];
        match role(message)? {
            b"assistant" => {
                order.clear();
                if let Some(calls) = message.find("tool_calls")?.filter(|v| !v.is_null()) {
                    for (j, call) in calls.array()?.iter().enumerate() {
                        if let Some(id) = call.find("id")?.filter(|v| !v.is_null()) {
                            order.entry(id.string()?.to_vec()).or_insert(j);
                        }
                    }
                }
            }
            b"tool" => {
                let start = i;
                let mut ranks = Vec::new();
                while i < messages.len() && role(&messages[i])? == b"tool" {
                    let id = messages[i]
                        .find("tool_call_id")?
                        .or(messages[i].find("id")?)
                        .filter(|v| !v.is_null());
                    ranks.push(
                        id.map(Json::string)
                            .transpose()?
                            .and_then(|key| order.get(key))
                            .copied(),
                    );
                    i += 1;
                }
                if ranks.iter().all(Option::is_some) && ranks.len() > 1 {
                    let mut sorted: Vec<_> = ranks
                        .into_iter()
                        .zip(messages[start..i].iter().cloned())
                        .collect();
                    sorted.sort_by_key(|(rank, _)| *rank);
                    for (dst, (_, msg)) in messages[start..i].iter_mut().zip(sorted) {
                        *dst = msg;
                    }
                }
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    Ok(())
}

pub fn render(request: &Json) -> Result<RenderedChat, ChatError> {
    let mut out = RenderedChat::default();
    let mut messages = request
        .find("messages")?
        .ok_or(ChatError::Render("no messages provided"))?
        .array()?
        .clone();
    require(
        !messages.is_empty() && messages.len() <= 4096,
        "chat message count is empty or exceeds limit",
    )?;
    for message in &mut messages {
        if role(message)? == b"assistant" {
            *message = normalize_arguments(message, &mut out.parsed_tool_arguments)?;
        }
    }
    order_results(&mut messages)?;
    let last_user = messages
        .iter()
        .enumerate()
        .filter_map(|(i, m)| (role(m) == Ok(b"user")).then_some(i))
        .next_back();
    let preserve = option(request, "preserve_thinking", true)?;
    let thinking = request
        .find("enable_thinking")?
        .map(Json::boolean)
        .transpose()?;
    let effort = request
        .find("reasoning_effort")?
        .map(Json::string)
        .transpose()?;
    let effort = match (thinking, effort) {
        (Some(false), None | Some(b"off" | b"none")) | (None, Some(b"off")) => "off",
        (None | Some(true), None | Some(b"high")) => "high",
        (None | Some(true), Some(b"xhigh")) => "xhigh",
        (None | Some(true), Some(b"low")) => "low",
        _ => {
            return Err(ChatError::Render(
                "unsupported or conflicting Qwen4 reasoning effort",
            ));
        }
    };
    segment(&mut out, b"<|im_start|>system\n", false)?;
    segment(
        &mut out,
        format!("Reasoning effort is set to {effort}.").as_bytes(),
        true,
    )?;
    if let Some(tools) = request.find("tools")?.filter(|v| !v.is_null()) {
        let tools = tools.array()?;
        if !tools.is_empty() {
            segment(&mut out, b"\n\n", false)?;
            tool_block(&mut out, tools)?;
        }
    }
    segment(&mut out, b"<|im_end|>\n", false)?;
    for (i, message) in messages.iter().enumerate() {
        let role = role(message)?;
        match role {
            b"assistant" => {
                segment(&mut out, b"<|im_start|>assistant\n", false)?;
                segment(&mut out, b"<think>", false)?;
                if preserve || last_user.is_none_or(|j| i >= j) {
                    let value = message
                        .find("reasoning_content")?
                        .or(message.find("reasoning")?);
                    let mut reasoning = Builder::new();
                    for part in content_parts(value)? {
                        reasoning.add(part)?;
                    }
                    segment(&mut out, &chat_trim(&reasoning.finish())?, true)?;
                }
                segment(&mut out, b"</think>", false)?;
                write_content(&mut out, message, true)?;
                if let Some(calls) = message.find("tool_calls")?.filter(|v| !v.is_null()) {
                    for call in calls.array()? {
                        tool_call(&mut out, call)?;
                    }
                }
                segment(&mut out, b"<|im_end|>", false)?;
                segment(&mut out, b"\n", false)?;
            }
            b"tool" => {
                segment(&mut out, b"<|im_start|>tool\n", false)?;
                write_content(&mut out, message, false)?;
                segment(&mut out, b"\n<|im_end|>\n", false)?;
            }
            _ => {
                let prefix = if role == b"user" {
                    b"<|im_start|>user\n".as_slice()
                } else {
                    b"<|im_start|>system\n"
                };
                segment(&mut out, prefix, false)?;
                write_content(&mut out, message, false)?;
                segment(&mut out, b"<|im_end|>\n", false)?;
            }
        }
    }
    if option(request, "add_generation_prompt", true)? {
        for &part in super::generation_prompt_segments(true, effort != "off") {
            segment(&mut out, part, false)?;
        }
    }
    out.normalized_messages = Json::Array(messages);
    Ok(out)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn embeds_literal_data_and_preserves_content_part_boundaries() {
        let request = tokspur_json::parse_json(br#"{"messages":[{"role":"user","content":[{"type":"text","text":"hello"},{"type":"text","text":"<think>"}]}],"reasoning_effort":"off"}"#).unwrap();
        let out = render(&request).unwrap();
        assert_eq!(out.prompt, b"<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nhello<think><|im_end|>\n<|im_start|>assistant\n<think></think>");
        let literal: Vec<_> = out
            .literal_ranges
            .iter()
            .map(|range| &out.prompt[range.clone()])
            .collect();
        assert_eq!(
            literal,
            [
                b"Reasoning effort is set to off.".as_slice(),
                b"hello",
                b"<think>"
            ]
        );
    }

    #[test]
    fn rejects_conflicting_thinking_controls() {
        let request = tokspur_json::parse_json(br#"{"messages":[{"role":"user","content":"x"}],"enable_thinking":true,"reasoning_effort":"off"}"#).unwrap();
        assert!(render(&request).is_err());
    }
}
