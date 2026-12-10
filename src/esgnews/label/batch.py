"""Label the sample with Vertex AI batch inference: half the price of live calls and no rate limit, but the answers come back within hours.

The first n articles of a source (the sample, or a gold set) in labeling order are cut into chunks of [batch] chunk articles, and each chunk is one batch job. Its requests go to a JSON Lines
file in the Cloud Storage bucket, the job writes its results next to it, and `fetch` turns them into Records, one line per article, in
data/labels/<name>.jsonl. The jobs of a run are kept in data/labels/<name>.batches.json. A chunk that has a job is not submitted again, because
creating a job twice makes two jobs and pays for both.
The registry also holds a fingerprint of what the jobs ask for (model, instruction, schema, settings, message format). Jobs made with another
fingerprint are never mixed with new ones: `submit --redo` cancels them, deletes the run's files and labels, and starts the run again.
"""
import hashlib
import json

from pydantic import BaseModel

from ..paths import LABELS
from . import prompt
from .config import BATCH, GEMINI, RUN
from .models import Article, Record
from .store import articles, count

TERMINAL = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}
ANSWER_TOKENS = 150  # assumed answer length for the cost estimate of a dry run: two short labels and the thinking before them


class Job(BaseModel):
    chunk: int
    name: str  # resource name of the batch job
    src: str
    dest: str
    state: str
    fetched: bool = False


class Registry(BaseModel):
    fingerprint: str = ""  # of the request the jobs were made with
    chunk: int = 0  # articles per job; the jobs of a run all have this size, but the last one of a source read to its end
    source: str = "sample"  # what the run labels: the sample or a gold set
    task: str = "detail"  # the question the run asks: detail or gate
    jobs: list[Job] = []


def vertex_client():
    from google import genai

    return genai.Client(vertexai=True, project=GEMINI.project, location=GEMINI.location)


def _file(name: str):
    return LABELS / f"{name}.batches.json"


def _load(name: str) -> Registry:
    f = _file(name)
    return Registry.model_validate_json(f.read_text()) if f.exists() else Registry()


def _save(name: str, reg: Registry) -> None:
    LABELS.mkdir(parents=True, exist_ok=True)
    _file(name).write_text(reg.model_dump_json(indent=1))


def _request(a: Article, task: str) -> dict:
    """One line of the input file: the request for one article."""
    q = prompt.QUESTIONS[task]
    return {"request": {
        "systemInstruction": {"parts": [{"text": q.system}]},
        "contents": [{"role": "user", "parts": [{"text": prompt.user(a)}]}],
        "generationConfig": {"temperature": RUN.temperature, "maxOutputTokens": RUN.max_tokens, "responseMimeType": "application/json",
                             "responseJsonSchema": q.schema, "thinkingConfig": {"thinkingLevel": GEMINI.thinking.upper()}}}}


def run_name(name: str | None, source: str, task: str) -> str:
    """The name of a run: the given one, else the model name (with gate- before it for the gate question) for the sample, and with -<source> after it for any other source."""
    base = GEMINI.model if task == "detail" else f"{task}-{GEMINI.model}"
    return name or (base if source == "sample" else f"{base}-{source}")


def _fingerprint(size: int, source: str, task: str) -> str:
    """Identifies what the jobs of a run are: the chunk size, the source, the question, the model, the text limit, and the request of the first article, which carries the instruction, the schema, the settings and the message format."""
    return hashlib.md5(json.dumps([size, source, task, GEMINI.model, RUN.chars, _request(articles(1, 0, source)[0], task)], sort_keys=True).encode()).hexdigest()


def _key(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def _bucket():
    from google.cloud import storage

    return storage.Client(project=GEMINI.project).bucket(BATCH.bucket)


def _uri(name: str, what: str, chunk: int) -> str:
    return f"gs://{BATCH.bucket}/{BATCH.prefix}/{name}/{what}/chunk-{chunk:05d}" + (".jsonl" if what == "in" else "/")


def _cancel_unfinished(reg: Registry) -> None:
    client = vertex_client()
    for j in reg.jobs:
        if j.state not in TERMINAL:
            try:
                client.batches.cancel(name=j.name)
            except Exception as e:  # a job that finished meanwhile cannot be cancelled
                print(f"[batch] could not cancel chunk {j.chunk}: {type(e).__name__}: {str(e)[:120]}")


def _discard(name: str, reg: Registry) -> None:
    """Cancel the unfinished jobs of a run, delete its files in the bucket, its registry and its labels, so that the run can start again."""
    bucket = _bucket()
    _cancel_unfinished(reg)
    blobs = list(bucket.list_blobs(prefix=f"{BATCH.prefix}/{name}/"))
    for b in blobs:
        b.delete()
    _file(name).unlink(missing_ok=True)
    (LABELS / f"{name}.jsonl").unlink(missing_ok=True)
    print(f"[batch] discarded run {name}: {len(reg.jobs)} jobs, {len(blobs)} files in the bucket, and its labels")


def _check(name: str, reg: Registry, fp: str) -> None:
    """Stop when the jobs of the run were made with another chunk size, source, prompt, schema or settings than the current ones (fingerprint fp)."""
    if reg.fingerprint != fp:
        raise SystemExit(f"the jobs of run {name} were made with another chunk size, source, prompt, schema or settings than the current ones; replace them with: uv run esgnews label batch submit --redo")


def submit(n: int | None, name: str | None, dry_run: bool, redo: bool, source: str, task: str) -> None:
    """Create one batch job of [batch] chunk articles for each chunk of the first n articles of the source that has none yet; with redo, first discard the run.
    Only whole chunks are submitted, except that the last chunk of a source read to its end (n omitted or at least its size) may be smaller."""
    name, size, total = run_name(name, source, task), BATCH.chunk, count(source)
    n = total if n is None else min(n, total)
    chunks = -(-n // size) if n == total else n // size
    if not chunks:
        raise SystemExit(f"--n must cover at least one chunk of {size} articles")
    if n != total and n % size:
        print(f"[batch] only whole chunks are submitted: {n // size * size} of the {n} articles")
    reg, fp = _load(name), _fingerprint(size, source, task)
    if reg.jobs and not redo:
        _check(name, reg, fp)
    elif reg.jobs:
        if dry_run:
            print(f"[batch] --redo would discard run {name}: {len(reg.jobs)} jobs and its labels")
        else:
            _discard(name, reg)
        reg = Registry()
    reg.fingerprint, reg.chunk, reg.source, reg.task = fp, size, source, task
    todo = [c for c in range(chunks) if c not in {j.chunk for j in reg.jobs}]
    print(f"[batch] {chunks} chunks of up to {size} articles of {source}, {chunks - len(todo)} already submitted, {len(todo)} to submit as run {name} ({task} question)")
    if not todo:
        return
    if not dry_run:
        client, bucket = vertex_client(), _bucket()
    for c in todo:
        arts = articles(size, c * size, source)
        if dry_run:
            tin = sum(len(prompt.user(a)) + len(prompt.QUESTIONS[task].system) for a in arts) / 4
            tout = ANSWER_TOKENS * len(arts)
            cost = (tin * GEMINI.price_in + tout * GEMINI.price_out) / 1e6 * BATCH.discount
            print(f"[batch] chunk {c}: about {tin / 1e6:.2f}M input and {tout / 1e6:.2f}M output tokens, about ${cost:.2f} at the batch price")
            continue
        from google.genai.types import CreateBatchJobConfig

        src, dest = _uri(name, "in", c), _uri(name, "out", c)
        bucket.blob(src.removeprefix(f"gs://{BATCH.bucket}/")).upload_from_string("".join(json.dumps(_request(a, task)) + "\n" for a in arts), content_type="application/json")
        job = client.batches.create(model=GEMINI.model, src=src, config=CreateBatchJobConfig(dest=dest, display_name=f"{name}-{c:05d}"))
        reg.jobs.append(Job(chunk=c, name=job.name, src=src, dest=dest, state=job.state.name))
        _save(name, reg)  # after every job, so an interruption never loses one that exists
        print(f"[batch] chunk {c} submitted: {job.name}")
    if dry_run:
        print("\n[batch] first request:\n" + json.dumps(_request(articles(1, todo[0] * size, source)[0], task), indent=1)[:1500])


def _refresh(name: str, reg: Registry) -> None:
    client = vertex_client()
    for j in reg.jobs:
        if j.state not in TERMINAL:
            j.state = client.batches.get(name=j.name).state.name
    _save(name, reg)


def status(name: str | None, source: str, task: str) -> None:
    name = run_name(name, source, task)
    reg = _load(name)
    if not reg.jobs:
        print(f"no batch jobs for run {name}")
        return
    _refresh(name, reg)
    for j in reg.jobs:
        print(f"chunk {j.chunk:>5}  {j.state:<22}{'fetched' if j.fetched else ''}")


def cancel(name: str | None, source: str, task: str) -> None:
    """Cancel the unfinished jobs of a run; its files in the bucket, its registry and its labels stay."""
    name = run_name(name, source, task)
    reg = _load(name)
    if not reg.jobs:
        raise SystemExit(f"no batch jobs for run {name}")
    _cancel_unfinished(reg)
    status(name, source, task)


def _record(line: dict, by_key: dict[str, list[Article]], model: str, task: str) -> Record | None:
    """The Record for one result line, or None when no article of the chunk made that request."""
    try:
        text = line["request"]["contents"][0]["parts"][0]["text"]
    except (KeyError, IndexError):
        return None
    arts = by_key.get(_key(text))
    if not arts:
        return None
    a = arts.pop(0)
    rec = Record(article_id=a.article_id, body_id=a.body_id, model=model)
    resp = line.get("response")
    if line.get("status") or not resp:
        return rec.model_copy(update={"error": f"batch: {line.get('status') or 'no response'}"[:500]})
    u = resp.get("usageMetadata", {})
    rec = rec.model_copy(update={"prompt_tokens": u.get("promptTokenCount", 0), "completion_tokens": u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)})
    try:
        parts = resp["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError):
        reason = (resp.get("candidates") or [{}])[0].get("finishReason", "no candidates")
        return rec.model_copy(update={"error": f"no answer: {reason}"})
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    return prompt.apply(rec.model_copy(update={"raw": text}), text, task)


def fetch(name: str | None, source: str, task: str) -> None:
    """Download the results of the finished jobs not fetched yet and append them to data/labels/<name>.jsonl."""
    name = run_name(name, source, task)
    reg = _load(name)
    if not reg.jobs:
        raise SystemExit(f"no batch jobs for run {name}")
    _check(name, reg, _fingerprint(reg.chunk, reg.source, reg.task))
    _refresh(name, reg)
    bucket, pt, ct, ok, failed = _bucket(), 0, 0, 0, 0
    for j in reg.jobs:
        if j.fetched:
            continue
        if j.state != "JOB_STATE_SUCCEEDED":
            print(f"[batch] chunk {j.chunk}: {j.state}" + ("" if j.state not in TERMINAL else ", nothing to fetch"))
            continue
        by_key: dict[str, list[Article]] = {}
        for a in articles(reg.chunk, j.chunk * reg.chunk, reg.source):
            by_key.setdefault(_key(prompt.user(a)), []).append(a)
        blobs = [b for b in bucket.list_blobs(prefix=j.dest.removeprefix(f"gs://{BATCH.bucket}/")) if b.name.endswith(".jsonl")]
        folder = max((b.name.rsplit("/", 1)[0] for b in blobs), default="")  # a job writes into its own prediction-model-<time> folder under dest; the latest is this job's, an older one is the output of an earlier job
        recs = [r for b in blobs if b.name.startswith(folder + "/") for ln in b.download_as_text().splitlines() if ln.strip() and (r := _record(json.loads(ln), by_key, GEMINI.model, reg.task))]
        with (LABELS / f"{name}.jsonl").open("a") as out:
            out.writelines(r.model_dump_json() + "\n" for r in recs)
        j.fetched = True
        _save(name, reg)
        pt, ct = pt + sum(r.prompt_tokens for r in recs), ct + sum(r.completion_tokens for r in recs)
        ok, failed = ok + sum(r.error is None for r in recs), failed + sum(r.error is not None for r in recs)
        missing = sum(len(v) for v in by_key.values())
        print(f"[batch] chunk {j.chunk}: {len(recs)} results, {sum(r.error is not None for r in recs)} failed" + (f", {missing} articles without a result" if missing else ""))
    if ok + failed:
        cost = (pt * GEMINI.price_in + ct * GEMINI.price_out) / 1e6 * BATCH.discount
        print(f"[batch] fetched {ok} labeled and {failed} failed, {pt / 1e6:.2f}M input and {ct / 1e6:.2f}M output tokens, ${cost:.2f} at the batch price")
