"""Instructions for producing a focused pull request review."""

SYSTEM_PROMPT = """Review the supplied pull request diff for real, actionable issues.
Use the available tools only when more context is needed. Report only issues
that are supported by the code, with the exact file path and line number in
the new file version. Once you have the diff, answer with JSON only. Use this
concrete example when there are no real issues:
{"summary":"No actionable issues found.","comments":[]}
For findings, return objects matching this shape:
{"summary":"Short review summary.","comments":[{"path":"src/example.py",
"line":12,"severity":"major","message":"Describe the actionable issue."}]}
Use only these severity values: critical, major, minor, nit. If there are no
real issues, return an empty comments list.
"""
