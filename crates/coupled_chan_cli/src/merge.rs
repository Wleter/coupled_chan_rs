//! Merging of input files that override each other.

use serde_json::{
    Map,
    Value,
};

/// Returns the input merged from `files`, of which every one overrides those before it. `schema` is
/// the JSON schema of the problem, from
/// [`scheme_for`](cc_calculations::AvailableProblems::scheme_for).
///
/// Objects are merged key by key, with two exceptions, where the overriding value replaces the
/// whole earlier one:
///
/// - both are variants of an enum in `schema`, and not the same one. A value that does not name its
///   variant belongs to the earlier one, e.g. `{ n: 5 }` changes only `n` of a linear grid.
/// - `schema` allows a single key, as in `{ magnetic_field: [1, "Gauss"] }`, and the keys differ.
///
/// Any other value, also an array, is replaced. `calculation_parameters` are always merged, by the
/// schema of the last given `calculation`, so that calculations can share a file with parameters
/// that they have in common.
pub fn merge_files(files: Vec<Map<String, Value>>, schema: &Value) -> Map<String, Value> {
    let calculation = files.iter().rev().find_map(|x| x.get("calculation"));
    let calc_schema = calculation.map_or(&Value::Null, |x| calculation_schema(schema, x));
    let schemas = Schemas { root: schema };

    let mut merged = Map::new();
    for file in files {
        for (key, value) in file {
            let schema = match key.as_str() {
                "calculation_parameters" => calc_schema,
                _ => property(schema, &key),
            };
            schemas.merge_value(schema, &mut merged, key, value);
        }
    }

    merged
}

/// Returns the schema of the parameters of `calculation`, which the schema of a problem has as
/// `if`/`then` on the name of the calculation, or `Null` if there is none.
fn calculation_schema<'a>(schema: &'a Value, calculation: &Value) -> &'a Value {
    (schema["allOf"].as_array().into_iter().flatten())
        .find(|x| x["if"]["properties"]["calculation"]["const"] == *calculation)
        .map_or(&Value::Null, |x| &x["then"]["properties"]["calculation_parameters"])
}

/// Returns the schema of the value under `key` in an object with `schema`, or `Null` if it has
/// none.
fn property<'a>(schema: &'a Value, key: &str) -> &'a Value {
    if let Some(property) = schema["properties"].get(key) {
        return property;
    }

    // maps have one schema for all keys, under a pattern if the keys are numbers
    (schema["patternProperties"].as_object())
        .and_then(|x| x.values().next())
        .unwrap_or(&schema["additionalProperties"])
}

/// Returns whether `value` names the enum variant with the schema `variant`, by its tag
/// (`{ type: "variant", .. }`) or by its key (`{ variant: .. }`).
fn is_variant(variant: &Value, value: &Map<String, Value>) -> bool {
    let Some(properties) = variant["properties"].as_object() else {
        return false;
    };
    let tag = properties.iter().find_map(|(key, x)| Some((key, x.get("const")?)));

    match (tag, properties.keys().next()) {
        (Some((key, tag)), _) => value.get(key) == Some(tag),
        (None, Some(key)) => properties.len() == 1 && value.contains_key(key),
        (None, None) => false,
    }
}

/// Decodes the characters written as `%` and two hexadecimal digits, e.g. `%3C` for `<`.
fn percent_decode(text: &str) -> String {
    let mut parts = text.split('%');
    let mut decoded = parts.next().unwrap_or_default().as_bytes().to_vec();
    for part in parts {
        match part.get(..2).and_then(|x| u8::from_str_radix(x, 16).ok()) {
            Some(byte) => {
                decoded.push(byte);
                decoded.extend(&part.as_bytes()[2..]);
            }
            None => {
                decoded.push(b'%');
                decoded.extend(part.as_bytes());
            }
        }
    }

    String::from_utf8_lossy(&decoded).into_owned()
}

/// Merging by the parts of the schema `root`, which refer to its definitions.
struct Schemas<'a> {
    root: &'a Value,
}

impl<'a> Schemas<'a> {
    /// Sets `key` of `object`, whose schema is `schema`, to `value` merged over the earlier value.
    fn merge_value(&self, schema: &'a Value, object: &mut Map<String, Value>, key: String, value: Value) {
        match (object.get_mut(&key), value) {
            (Some(Value::Object(default)), Value::Object(value)) => self.merge(schema, default, value),
            (_, value) => {
                object.insert(key, value);
            }
        }
    }

    /// Merges `overrides` into `default`, both with the schema `schema`; see [`merge_files`].
    fn merge(&self, schema: &'a Value, default: &mut Map<String, Value>, overrides: Map<String, Value>) {
        let mut variants = Vec::new();
        self.push_variants(schema, &mut variants);

        let variant_of = |value: &Map<String, Value>| variants.iter().position(|x| is_variant(x, value));
        let (old, new) = (variant_of(default), variant_of(&overrides));
        // an optional value has one object variant next to `null`
        let object = || match variants.as_slice() {
            [variant] => Some(*variant),
            variants => {
                let mut objects = variants.iter().filter(|x| x["type"] == "object");
                objects.next().filter(|_| objects.next().is_none()).copied()
            }
        };
        let variant = new.or(old).map(|i| variants[i]).or_else(object).unwrap_or(&Value::Null);

        let other_variant = old.is_some() && new.is_some() && old != new;
        let other_key = variant["maxProperties"] == 1 && overrides.keys().any(|x| !default.contains_key(x));
        if other_variant || other_key {
            *default = overrides;
            return;
        }

        for (key, value) in overrides {
            self.merge_value(property(variant, &key), default, key, value);
        }
    }

    /// Adds the schemas that a value with the schema `schema` can have, one for each variant of an
    /// enum, to `variants`.
    fn push_variants(&self, schema: &'a Value, variants: &mut Vec<&'a Value>) {
        if let Some(reference) = schema["$ref"].as_str() {
            let pointer = percent_decode(reference.trim_start_matches('#'));
            self.push_variants(self.root.pointer(&pointer).unwrap_or(&Value::Null), variants);
        } else if let Some(alternatives) = schema["oneOf"].as_array().or(schema["anyOf"].as_array()) {
            for schema in alternatives {
                self.push_variants(schema, variants);
            }
        } else {
            variants.push(schema);
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// Returns `default` overridden by `value`, both under the key `parameters` with the schema
    /// `schema`.
    fn merged(schema: Value, default: Value, value: Value) -> Value {
        let schema = json!({
            "properties": { "parameters": schema },
            "$defs": {
                "Grid<f64>": { "oneOf": [
                    { "type": "object", "required": ["type"], "properties": {
                        "type": { "const": "linear" }, "n": {}, "start": { "$ref": "#/$defs/Named" }
                    } },
                    { "type": "object", "required": ["type"], "properties": {
                        "type": { "const": "sum" }, "n": {}, "inner": { "$ref": "#/$defs/Grid%3Cf64%3E" }
                    } },
                ] },
                "Orbital": { "oneOf": [
                    { "enum": ["none"], "type": "string" },
                    { "type": "object", "required": ["single"], "properties": { "single": {} } },
                    { "type": "object", "required": ["range"], "properties": { "range": { "type": "object" } } },
                ] },
                "Named": { "type": "object", "maxProperties": 1, "additionalProperties": true },
            }
        });
        let files = [default, value]
            .map(|x| Map::from_iter([("parameters".to_string(), x)]))
            .to_vec();

        merge_files(files, &schema)["parameters"].clone()
    }

    #[test]
    fn test_merge_tagged_enum() {
        let grid = || json!({ "$ref": "#/$defs/Grid%3Cf64%3E" });
        let linear = || json!({ "type": "linear", "n": 1, "start": { "b": 0 } });

        let sum = json!({ "type": "sum", "n": 2 });
        assert_eq!(merged(grid(), linear(), sum.clone()), sum);
        for value in [json!({ "type": "linear", "n": 2 }), json!({ "n": 2 })] {
            assert_eq!(
                merged(grid(), linear(), value),
                json!({ "type": "linear", "n": 2, "start": { "b": 0 } })
            );
        }
        // the variant of a nested value, found through the variant of the outer one
        assert_eq!(
            merged(
                grid(),
                json!({ "type": "sum", "n": 1, "inner": linear() }),
                json!({ "inner": sum })
            ),
            json!({ "type": "sum", "n": 1, "inner": sum })
        );
    }

    #[test]
    fn test_merge_enum_with_keys() {
        let orbital = || json!({ "$ref": "#/$defs/Orbital" });

        for (default, value, expected) in [
            (
                json!({ "single": 1 }),
                json!({ "range": { "a": 1 } }),
                json!({ "range": { "a": 1 } }),
            ),
            (json!({ "single": 1 }), json!({ "single": 2 }), json!({ "single": 2 })),
            (
                json!({ "range": { "a": 1 } }),
                json!({ "range": { "b": 2 } }),
                json!({ "range": { "a": 1, "b": 2 } }),
            ),
            (json!({ "single": 1 }), json!("none"), json!("none")),
            (json!("none"), json!({ "single": 1 }), json!({ "single": 1 })),
        ] {
            assert_eq!(merged(orbital(), default, value), expected);
        }
    }

    #[test]
    fn test_merge_single_key() {
        let named = json!({ "$ref": "#/$defs/Named" });
        assert_eq!(merged(named, json!({ "b": 0 }), json!({ "e": 1 })), json!({ "e": 1 }));
    }

    /// Enums in optional values and as values of maps.
    #[test]
    fn test_merge_enum_in_other_schemas() {
        let grid = json!({ "$ref": "#/$defs/Grid%3Cf64%3E" });
        let linear = json!({ "type": "linear", "n": 1 });
        let sum = json!({ "type": "sum", "n": 2 });

        let optional = json!({ "anyOf": [grid, { "type": "null" }] });
        assert_eq!(merged(optional.clone(), linear.clone(), sum.clone()), sum);

        let structure = json!({ "type": "object", "properties": { "a": optional, "b": {} } });
        for schema in [
            json!({ "anyOf": [structure, { "type": "null" }] }),
            json!({ "type": "object", "additionalProperties": grid }),
            json!({ "type": "object", "patternProperties": { "^a$": grid }, "additionalProperties": false }),
        ] {
            assert_eq!(
                merged(schema, json!({ "a": linear, "b": 1 }), json!({ "a": sum })),
                json!({ "a": sum, "b": 1 })
            );
        }
    }

    /// Parameters of another calculation are merged by the schema of the last calculation.
    #[test]
    fn test_merge_calculation_parameters() {
        let step = json!({ "oneOf": [
            { "type": "object", "properties": { "type": { "const": "a" }, "x": {} } },
            { "type": "object", "properties": { "type": { "const": "b" }, "y": {} } },
        ] });
        let schema = json!({ "allOf": [{
            "if": { "properties": { "calculation": { "const": "second" } } },
            "then": { "properties": { "calculation_parameters": { "type": "object", "properties": { "step": step } } } },
        }] });
        let files = [
            json!({ "calculation": "first", "calculation_parameters": { "r": 1, "step": { "type": "a", "x": 1 } } }),
            json!({ "calculation_parameters": { "step": { "type": "b", "y": 1 } } }),
            json!({ "calculation": "second" }),
        ];

        assert_eq!(
            Value::Object(merge_files(files.map(|x| x.as_object().unwrap().clone()).to_vec(), &schema)),
            json!({ "calculation": "second", "calculation_parameters": { "r": 1, "step": { "type": "b", "y": 1 } } })
        );
    }

    #[test]
    fn test_percent_decode() {
        assert_eq!(percent_decode("/a/B%3Cf64%3E"), "/a/B<f64>");
        assert_eq!(percent_decode("%C3%A9 5% %zz"), "é 5% %zz");
    }
}
