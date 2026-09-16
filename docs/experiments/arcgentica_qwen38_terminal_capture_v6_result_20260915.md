# Arcgentica terminal-round capture

The one-task post-hoc diagnostic used 349 startup-through-release seconds and produced 0 valid outputs.

The first provider response stopped normally after 261 tokens. The second response ended with `finish_reason=length` after exactly 16,384 completion tokens. It had 32,064 reasoning characters and zero content characters. Agentica therefore raised the recorded 16,384-token error correctly.

The failure is a model/interface behavior: Qwen stayed in thinking for the entire second round rather than emitting executable content or a typed final return. The next minimal compatibility test is the same post-hoc task with only `enable_thinking=false` added at the provider boundary. This run remains excluded from efficacy inference, and query labels were host-only.
