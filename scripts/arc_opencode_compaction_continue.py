"""Opt-in native OpenCode continuation override for autonomous ARC experiments.

Only the marked, exact default synthetic compaction continuation is changed.
Manual user messages, compaction summaries and overflow notices are untouched.
This module does not install itself or change any existing run.
"""
import hashlib
import json
from pathlib import Path

DEFAULT_CONTINUE = 'Continue if you have next steps, or stop and ask for clarification if you are unsure how to proceed.'
ARC_CONTINUE = (
    'Continue solving this ARC task autonomously using the supplied training evidence. '
    'Do not wait for clarification or permission to implement. '
    'Save your best general transform(grid) in solver.py and verify it with the unchanged training tests. '
    'Resolve uncertainty with the available evidence and deliver your best candidate. '
    'Keep query inputs out of executable work; query answers are unavailable.'
)


def plugin_source():
    return '''import { appendFile } from "node:fs/promises";
import { join } from "node:path";
const DEFAULT = %s;
const REPLACEMENT = %s;
export default async function ArcCompactionContinue({ directory }) {
  return {
    "experimental.chat.messages.transform": async (_input, output) => {
      for (const message of output.messages ?? []) {
        if (message.info?.role !== "user") continue;
        for (const part of message.parts ?? []) {
          if (part.type !== "text" || part.synthetic !== true ||
              part.metadata?.compaction_continue !== true || part.text !== DEFAULT) continue;
          part.text = REPLACEMENT;
          await appendFile(join(directory, "compaction-continuation.jsonl"), JSON.stringify({
            schema: "arc-native-compaction-continue-v1", time: Date.now(),
            message_id: message.info.id ?? null, part_id: part.id ?? null,
            action: "replace_marked_default_continuation"
          }) + "\\n");
        }
      }
    }
  };
}
''' % (json.dumps(DEFAULT_CONTINUE), json.dumps(ARC_CONTINUE))


def seed_compaction_continue_plugin(workspace: Path):
    """Stage one project-local plugin; caller must opt in before freezing config."""
    path = Path(workspace) / '.opencode/plugins/arc-compaction-continue.js'
    source = plugin_source()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != source:
        raise ValueError('Refusing to overwrite a different continuation plugin')
    path.write_text(source)
    return dict(schema='arc-native-compaction-continue-v1',
                plugin_path=str(path.relative_to(workspace)),
                sha256=hashlib.sha256(source.encode()).hexdigest(),
                scope='Exact marked synthetic continuation only; no query labels',
                installed=True, native_hook_execution_verified=False)
