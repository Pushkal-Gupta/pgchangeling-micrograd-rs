//! `trace` and `draw_dot` from the original's `Visualize/visualizeGraph.py`: the graph as
//! Graphviz DOT text, written the way the Python `graphviz` package 0.21 writes it.
//! Nodes are named by [`Value::id`] where Python uses `id()`.

use std::collections::HashSet;

use crate::pyfloat;
use crate::value::{topo_order, Value};
use crate::Error;

/// The nodes of a graph and its edges `(child, parent)`.
pub type Graph = (Vec<Value>, Vec<(Value, Value)>);

/// Every node `root` depends on (itself included) and every edge `(child, parent)`.
/// Python returns two sets; these are in depth-first order, without repeats.
#[must_use]
///
/// # Panics
///
/// Never: without a depth limit the walk cannot fail.
pub fn trace(root: &Value) -> Graph {
    trace_limited(root, None).expect("no depth limit")
}

/// [`trace`], failing with `Recursion` past `depth_limit` nested calls, like Python's
/// recursive `build`.
pub fn trace_limited(
    root: &Value,
    depth_limit: Option<usize>,
) -> Result<Graph, Error> {
    let nodes = topo_order(root, depth_limit)?;
    let mut edges = Vec::new();
    let mut seen: HashSet<(u64, u64)> = HashSet::new();
    for n in &nodes {
        for c in n.children() {
            if seen.insert((c.id(), n.id())) {
                edges.push((c, n.clone()));
            }
        }
    }
    Ok((nodes, edges))
}

fn is_dot_id(s: &str) -> bool {
    // graphviz.quoting.ID: ([a-zA-Z_][a-zA-Z0-9_]*|-?(\.[0-9]+|[0-9]+(\.[0-9]*)?))$, where
    // `$` also matches before one final newline.
    let s = s.strip_suffix('\n').unwrap_or(s);
    let b = s.as_bytes();
    if b.is_empty() {
        return false;
    }
    if b[0].is_ascii_alphabetic() || b[0] == b'_' {
        return b.iter().all(|c| c.is_ascii_alphanumeric() || *c == b'_');
    }
    let num = s.strip_prefix('-').unwrap_or(s);
    if let Some(frac) = num.strip_prefix('.') {
        return !frac.is_empty() && frac.bytes().all(|c| c.is_ascii_digit());
    }
    let (int, frac) = match num.split_once('.') {
        Some((i, f)) => (i, Some(f)),
        None => (num, None),
    };
    !int.is_empty()
        && int.bytes().all(|c| c.is_ascii_digit())
        && frac.map_or(true, |f| f.bytes().all(|c| c.is_ascii_digit()))
}

fn escape_quotes(s: &str) -> String {
    // A run of k backslashes before a quote: k stays when odd, becomes k + 1 when even.
    let mut out = String::with_capacity(s.len() + 2);
    let mut run = 0usize;
    for ch in s.chars() {
        if ch == '\\' {
            run += 1;
            out.push(ch);
            continue;
        }
        if ch == '"' && run % 2 == 0 {
            out.push('\\');
        }
        run = 0;
        out.push(ch);
    }
    out
}

/// `graphviz.quoting.quote`: the text as is when it is a DOT identifier (or HTML-like,
/// `<...>`), else in double quotes with unescaped quotes escaped.
#[must_use]
pub fn quote(s: &str) -> String {
    let html = s.starts_with('<') && (s.ends_with('>') || s.ends_with(">\n")) && s.len() >= 2;
    let keyword = ["node", "edge", "graph", "digraph", "subgraph", "strict"]
        .contains(&s.to_lowercase().as_str());
    if html || (is_dot_id(s) && !keyword) {
        s.to_string()
    } else {
        format!("\"{}\"", escape_quotes(s))
    }
}

/// `graphviz.quoting.quote_edge`: `node[:port[:compass]]`.
fn quote_edge(s: &str) -> String {
    let (node, rest) = match s.split_once(':') {
        Some((n, r)) => (n, Some(r)),
        None => (s, None),
    };
    let mut parts = vec![quote(node)];
    if let Some(rest) = rest {
        let (port, compass) = match rest.split_once(':') {
            Some((p, c)) => (p, Some(c)),
            None => (rest, None),
        };
        parts.push(quote(port));
        if let Some(c) = compass.filter(|c| !c.is_empty()) {
            parts.push(c.to_string());
        }
    }
    parts.join(":")
}

/// The DOT text the original's `draw_dot(root).source` gives: a record per node with its
/// label, data and grad (`%.4f`), an op node per computed node, and the edges.
#[must_use]
///
/// # Panics
///
/// When a node holds an int too large for a float, which Python's `%.4f` refuses too
/// (`OverflowError`); [`draw_dot_limited`] returns that error instead.
pub fn draw_dot(root: &Value) -> String {
    draw_dot_limited(root, None).expect("no depth limit")
}

/// [`draw_dot`], failing with `Recursion` as [`trace_limited`] does.
pub fn draw_dot_limited(root: &Value, depth_limit: Option<usize>) -> Result<String, Error> {
    let mut out = String::from("digraph {\n\tgraph [rankdir=LR]\n");
    for line in draw_dot_body(root, depth_limit)? {
        out.push_str(&line);
    }
    out.push_str("}\n");
    Ok(out)
}

/// The statements of the DOT text, one entry each with its tab and newline, as the
/// Python `Digraph.body` list holds them (a label may itself hold a newline).
pub fn draw_dot_body(root: &Value, depth_limit: Option<usize>) -> Result<Vec<String>, Error> {
    let (nodes, edges) = trace_limited(root, depth_limit)?;
    let mut body = Vec::new();
    for n in &nodes {
        let uid = n.id().to_string();
        let label = format!(
            "{{ {} | data {} | grad {} }}",
            n.label(),
            n.number().fixed4()?,
            pyfloat::fixed4(n.grad())
        );
        body.push(format!("\t{} [label={} shape=record]\n", quote(&uid), quote(&label)));
        let op = n.op();
        if !op.is_empty() {
            let opname = format!("{uid}{op}");
            body.push(format!("\t{} [label={}]\n", quote(&opname), quote(&op)));
            body.push(format!("\t{} -> {}\n", quote_edge(&opname), quote_edge(&uid)));
        }
    }
    for (a, b) in &edges {
        let head = format!("{}{}", b.id(), b.op());
        body.push(format!("\t{} -> {}\n", quote_edge(&a.id().to_string()), quote_edge(&head)));
    }
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quoting_follows_graphviz() {
        assert_eq!(quote("spam"), "spam");
        assert_eq!(quote("spam spam"), "\"spam spam\"");
        assert_eq!(quote("-4.2"), "-4.2");
        assert_eq!(quote(".42"), ".42");
        assert_eq!(quote("+"), "\"+\"");
        assert_eq!(quote("node"), "\"node\"");
        assert_eq!(quote("<<b>spam</b>>"), "<<b>spam</b>>");
        assert_eq!(quote("\""), "\"\\\"\"");
        assert_eq!(quote("\\\""), "\"\\\"\"");
        assert_eq!(quote("12tanh"), "\"12tanh\"");
    }

    #[test]
    fn notebook_graph_has_every_edge() {
        let a = Value::new(2.0);
        let b = &a + &a;
        b.backward();
        let dot = draw_dot(&b);
        assert_eq!(dot.matches(" -> ").count(), 2); // op node to b, a to op node
        assert!(dot.contains("data 4.0000 | grad 1.0000"));
    }
}
