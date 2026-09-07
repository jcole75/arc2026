"""Shared learner prompt/target contract for compact ARC proposal and repair."""
import json

SYSTEM = (
    'Infer one reusable ARC transformation from the demonstrations. Return JSON with '
    'rule, evidence, rejected_alternative, repair_reason, and program. The first four '
    'fields are concise strings totaling at most 250 words. program is complete Python '
    'with one synchronous transform(grid), using demonstrations only. Preserve input '
    'grids. Explain ambiguity honestly. If a previous program and training feedback '
    'are supplied, repair the demonstrated failure. Do not memorize complete grids or '
    'use task identifiers. Do not execute or predict query outputs.'
)


def learner_messages(teacher_request, explanation):
    """Never expose teacher-only corrected code or its verification to the learner."""
    context=json.loads(teacher_request['messages'][1]['content'])
    if set(explanation)!={'rule','evidence','rejected_alternative','repair_reason'}:
        raise ValueError('explanation fields differ from compact policy')
    learner={'demonstrations':context['demonstrations'],
             'previous_program':context['previous_program'],
             'training_feedback':context['previous_training_verifier']}
    target={**explanation,'program':teacher_request['verified_target_program']}
    return [{'role':'system','content':SYSTEM},
            {'role':'user','content':json.dumps(learner,ensure_ascii=False,separators=(',',':'))},
            {'role':'assistant','content':json.dumps(target,ensure_ascii=False,separators=(',',':'))}]
