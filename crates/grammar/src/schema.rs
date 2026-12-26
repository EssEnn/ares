//! JSON schemas.

use ares_api::Json;

use crate::{Error, numbers, references};

/// The most schemas inside each other that the engine may have to go down through, over every
/// reference: it calls itself for each. The stack of a compile has room for that many
/// (`crate::compile`).
pub(crate) const MOST_LEVELS: usize = 8192;

/// The schema the engine compiles for the schema in `text`.
///
/// llama-server reads a schema loosely: keywords it does not know are left
/// out, and what it knows it follows. The engine's own default refuses a
/// schema with a keyword it cannot serve; `lenient` makes it leave them out as
/// llama.cpp does. The white space between the parts of the JSON is the one
/// llama.cpp's grammars allow: one space, or a line break with some indent.
pub(crate) fn prepare(text: &str) -> Result<serde_json::Value, Error> {
    let schema: Json = serde_json::from_str(text)
        .map_err(|e| Error::Schema(format!("the JSON schema is not valid JSON: {e}")))?;
    // The engine takes its schemas as `serde_json`'s values, which keep the
    // order of the members (the feature `preserve_order`).
    Ok(serde_json::to_value(with_options(schema)?).expect("a JSON value is JSON"))
}

/// `schema` with the options every schema of a request is compiled with, and
/// with numbers and references the engine can hold.
pub(crate) fn with_options(mut schema: Json) -> Result<Json, Error> {
    match &schema {
        Json::Object(_) => {
            numbers::screen(&mut schema)?;
            let levels = references::levels(&schema);
            if levels > MOST_LEVELS {
                return Err(Error::Schema(format!(
                    "the JSON schema goes {levels} schemas deep over its references: a grammar can \
                     follow at most {MOST_LEVELS}"
                )));
            }
            if schema.get("x-guidance").is_none() {
                let options = Json::object([
                    ("lenient", Json::Bool(true)),
                    ("whitespace_flexible", Json::Bool(true)),
                    ("whitespace_pattern", Json::from(WHITESPACE)),
                ]);
                schema.insert("x-guidance", options);
            }
        }
        Json::Bool(_) => {}
        other => {
            return Err(Error::Schema(format!(
                "a JSON schema is an object or a boolean, got {}",
                other.kind()
            )));
        }
    }
    Ok(schema)
}

/// llama.cpp's `space ::= | " " | "\n"{1,2} [ \t]{0,20}`.
const WHITESPACE: &str = r"( |\n{1,2}[ \t]{0,20})?";
