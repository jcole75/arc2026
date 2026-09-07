"""Route unresolved student slots and merge teacher results without labels."""
import copy

from analyze_opencode_candidate_delivery import grid


def unresolved(submission,challenges):
    if set(submission)!=set(challenges):
        raise ValueError('student task panel differs')
    holes={}
    for task,content in challenges.items():
        rows=submission[task]
        if len(rows)!=len(content['test']):raise ValueError('student query count differs')
        missing=[]
        for index,row in enumerate(rows):
            if set(row)!={'attempt_1','attempt_2'}:raise ValueError('student slot schema differs')
            missing.extend((index,key) for key in ('attempt_1','attempt_2') if not grid(row[key]))
        if missing:holes[task]=missing
    return holes


def preserve_and_merge(student,teacher,challenges):
    holes=unresolved(student,challenges)
    if not set(teacher)<=set(holes):
        raise ValueError('teacher returned a task outside unresolved routing')
    result=copy.deepcopy(student)
    replacements=[]
    for task,rows in teacher.items():
        if len(rows)!=len(challenges[task]['test']):raise ValueError('teacher query count differs')
        for index,row in enumerate(rows):
            if set(row)!={'attempt_1','attempt_2'}:raise ValueError('teacher slot schema differs')
            for key in ('attempt_1','attempt_2'):
                if grid(result[task][index][key]):continue
                existing=[v for v in result[task][index].values() if grid(v)]
                candidate=next((v for v in row.values() if grid(v) and v not in existing),None)
                if candidate is not None:
                    result[task][index][key]=copy.deepcopy(candidate)
                    replacements.append({'task_id':task,'test_index':index,'slot':key})
    for task,rows in student.items():
        for index,row in enumerate(rows):
            for key,value in row.items():
                if grid(value) and result[task][index][key]!=value:
                    raise AssertionError('valid student slot changed')
    return result,replacements
