// Optional OpenCode project plugin. The host mounts feedback.sock only for a
// pinned training-feedback treatment; the default solver has no such socket.
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { createConnection } from 'node:net';
import { resolve } from 'node:path';

const MAX_SOURCE_BYTES = 200_000;
const MUTATION_TOOLS = new Set(['write', 'edit', 'patch', 'apply_patch']);

function sha256(source) {
  return createHash('sha256').update(source).digest('hex');
}

function requestFeedback(socketPath, source) {
  return new Promise((resolveResponse, reject) => {
    const socket = createConnection({path: socketPath});
    const chunks = [];
    socket.setTimeout(30_000);
    socket.on('connect', () => socket.write(JSON.stringify({source}) + '\n'));
    socket.on('data', chunk => chunks.push(Buffer.from(chunk)));
    socket.on('timeout', () => socket.destroy(new Error('feedback socket timeout')));
    socket.on('error', reject);
    socket.on('end', () => {
      try { resolveResponse(JSON.parse(Buffer.concat(chunks).toString('utf8'))); }
      catch (error) { reject(error); }
    });
  });
}

export default async function InlineTrainingFeedback({directory}) {
  const solverPath = resolve(directory, 'solver.py');
  const socketPath = process.env.ARC_TRAIN_FEEDBACK_SOCKET || '/bridge/feedback.sock';
  let lastObservedHash = null;
  try { lastObservedHash = sha256(await readFile(solverPath)); }
  catch { /* A newly created solver is a mutation. */ }
  return {
    'tool.execute.after': async (input, output) => {
      if (!MUTATION_TOOLS.has(input.tool)) return;
      let source;
      try { source = await readFile(solverPath); }
      catch { return; }
      if (source.length > MAX_SOURCE_BYTES) return;
      const sourceHash = sha256(source);
      if (sourceHash === lastObservedHash) return;
      lastObservedHash = sourceHash;
      let report;
      try { report = await requestFeedback(socketPath, source.toString('utf8')); }
      catch (error) { report = {status: 'unavailable', error: String(error).slice(0, 160)}; }
      // A concurrent or unexpected file change makes the response inapplicable.
      let postSource;
      try { postSource = await readFile(solverPath); }
      catch { return; }
      if (sha256(postSource) !== sourceHash) return;
      if (report.source_sha256 && report.source_sha256 !== sourceHash) return;
      const status = ['pass', 'fail', 'timeout', 'unavailable'].includes(report.status) ? report.status : 'unavailable';
      const feedback = typeof report.feedback === 'string' ? report.feedback.slice(0, 3000) : '';
      const detail = status === 'unavailable' ? 'Host verifier unavailable; training result unknown.' :
        status === 'timeout' ? 'Host verifier timed out; training result unknown.' : feedback;
      output.output += `\nHOST_TRAIN_VERIFY source_sha256=${sourceHash} status=${status}\n${detail}`;
    },
  };
}
