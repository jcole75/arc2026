# Direct-grid priority router · prospective OpenCode pair

Run a matched control then treatment on the frozen 30-task all-multi public-evaluation panel (63 official outputs). Both use Qwen3.8-27B NVFP4/vLLM, c15 continuous admission, the same seed, prompt, tools, rescue policy, context, and a 1,800-second OpenCode clock. Only explicit task order differs.

The treatment ranks tasks by the mean pixel accuracy of two no-thinking LOO direct-grid predictions. It interleaves one bottom-quintile exploration task after every four tasks from the top four quintiles. It never removes a task. The two screening samples cost 263.251 generation seconds, which is added to the treatment denominator. All 63 outputs remain in the official-equivalent score denominator.

Primary endpoint: correct top-2 outputs per charged hour. Secondary endpoints: official task-macro top-2 points, tasks completed, and score-time curve. Promote only if the treatment's primary rate exceeds control after screening overhead and the gain is not explained solely by one anomalous task. This exposed pair is development evidence.
