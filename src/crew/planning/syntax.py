"""Behavior-tree syntax shared by the planner and MCP resource."""

TREE_SYNTAX_GUIDE = """Crew behavior-tree syntax

A behavior tree is a JSON object with one root node. Every node has a type.
Choose a registered leaf name and use its argument schema exactly.

Control flow
- sequence has a children array. Children run in order, stopping on failure.
  Use it when a later step needs a result from an earlier step.
- selector has a children array. It tries ordered alternatives, stopping on success.
- parallel has a children array. Children run concurrently, and all must succeed.
  Put steps that depend on each other in a sequence inside one branch.

Decorators
- inverter has one child and reverses its success or failure.
- retry has one child and a positive integer attempts, including the first try.
- timeout has one child and positive seconds. The child is cancelled at the deadline.

Leaves and data
- action and condition use a registered name and an args object. A condition
  succeeds on true and fails on false.
- On an action, save_as names its result for later use in this tree.
  Use each name once. Only refer to results from earlier steps.
- Use {"$input":"name"} for a named execution input, or {"$output":"name"} for
  the entire named result of an earlier action. Each reference is a JSON object
  containing exactly that key. Parallel branches can use results from earlier
  steps. Their sibling results become available after the parallel node finishes.

Data operations
- When available, data_transform applies steps such as get, filter, count_by,
  sort, project, and take to a JSON value. Paths are arrays of object keys or
  array indices. An empty path selects the value itself.
- Use collection_write to append records and collection_query for scoped
  filters and sorting. A query returns an array of stored records.
- A saved tree is a named action. Pass its declared inputs in args. Its
  result is the map of named outputs from that tree.

Example with an ordered step and a fallback
{
  "type": "selector",
  "children": [
    {
      "type": "sequence",
      "children": [
        {"type": "condition", "name": "equals", "args": {
          "left": {"$input": "approved"}, "right": true
        }},
        {"type": "action", "name": "echo", "args": {
          "text": {"$input": "draft"}
        }, "save_as": "approved_draft"}
      ]
    },
    {"type": "action", "name": "echo", "args": {"text": "Draft needs review"}}
  ]
}

Handoffs between separately started trees
- Use channel_send with channel and value to queue a message.
- Use channel_receive with the same channel and optional timeout_seconds to
  consume one message. It returns a message with id, channel, and value, or null
  upon timeout. A timeout_seconds of zero checks immediately.
- When asked for separate sender and receiver trees, each has its own inputs and
  outputs. Match the channel names exactly and submit each root separately.
  Use the channel to transfer data between the trees.

One sender root
{"type":"action","name":"channel_send","args":{
  "channel":"editorial-drafts","value":{"$input":"draft"}
}}

One receiver root
{"type":"action","name":"channel_receive","args":{
  "channel":"editorial-drafts","timeout_seconds":15
},"save_as":"received_draft"}
"""
