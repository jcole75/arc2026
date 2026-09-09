"""Read-only presentation helpers for archived ARC solver records."""
import ast


def source_delivery_state(record):
    """Distinguish generated source from the pre-created NotImplemented stub."""
    source = record.get('solver_source_final') or record.get('source') or ''
    written = bool(source.strip())
    if written:
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            pass  # A generated but invalid file was still written.
        else:
            transform = next((node for node in tree.body
                              if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                              and node.name == 'transform'), None)
            if transform is not None:
                body = list(transform.body)
                if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                    body = body[1:]
                if len(body) == 1 and isinstance(body[0], ast.Raise):
                    error = body[0].exc
                    error = error.func if isinstance(error, ast.Call) else error
                    if isinstance(error, ast.Name) and error.id == 'NotImplementedError':
                        written = False
    training_ok = record.get('training_ok_final', record.get('training_ok'))
    return {'source_written': written,
            'source_training_verified': written and training_ok is True}
