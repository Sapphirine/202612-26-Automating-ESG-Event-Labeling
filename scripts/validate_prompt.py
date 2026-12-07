"""Check the labeling prompt on a few articles, live and streamed. One file, standard library only, nothing imported from esgnews, every setting below.

    python3 scripts/validate_prompt.py          # every case
    python3 scripts/validate_prompt.py 1 6      # cases 1 and 6

It sends each article the way the batch jobs do (system instruction, the message "Date / Title / text", the same JSON schema and generation settings),
prints the answer as it streams in, then checks that it is valid for the schema and compares it with the label expected for the case.
It needs the credentials of `gcloud auth application-default login` (the authorized-user file in ~/.config/gcloud, or the one named by
GOOGLE_APPLICATION_CREDENTIALS); the token is fetched with the refresh token over plain HTTPS.

SYSTEM and SCHEMA are a copy of configs/label.toml (task) as it was when this file was made; change them here to try a different prompt,
then copy the change back. The cases are made-up articles about made-up companies, and the expected labels are one reasonable reading, not ground truth.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

PROJECT = 'project-c1446e12-ffa7-4afc-ab1'
LOCATION = "global"
MODEL = 'gemini-3.8-flash'
THINKING = 'MEDIUM'  # LOW, MEDIUM, HIGH or XHIGH for Gemini 4
MAX_TOKENS = 2048  # thinking tokens count against it
TEMPERATURE = 0.0
SHOW_THOUGHTS = True  # print the thought summaries the model streams before its answer
PRICE_IN, PRICE_OUT = 0.75, 3.75  # USD per million tokens, live (not batch) prices
MAX_WAIT = 60  # longest pause between two attempts after a rate limit or a server error, in seconds

SYSTEM = """You classify financial news articles by the ESG matter they report, using the MSCI ESG key issue framework. You get the article's date, title and full text (a paragraph of an article may come without date and title), and you answer with one JSON object and nothing else. Decide in this order:

1. Is the article directly about an environmental, social or governance matter? Ordinary market, earnings or deal news is not, and neither is a matter whose ESG side you could only infer from a loosely related topic, such as a share price move. If it is not, "issues" is ["none"], "scope" is "none" and "impact_type" is "none"; and only then are they "none".
2. Whom is the matter about? "scope": "company" (one or more named companies), "industry" (a whole industry or sector, or a group of companies as such), "general" (a government, a regulator, the whole market, or no particular party).
3. Which key issues does it concern? "issues": each written exactly as in the list below, the most relevant first, at most 3, and none that the article only mentions in passing. Choose by what the matter would be assessed on in the MSCI key issue framework, not by the general topic of the article or by the kind of company involved. The matter need not be a company's own performance: an appointment, a regulation, a funding programme or a comment on ESG also gets the issue it is closest to.
4. What does it mean for the party named in "scope"? "impact_type": "opportunity" (good for its ESG standing, or an ESG-related business opportunity), "risk" (bad for it, or an ESG-related exposure), "cannot_distinguish" (the matter is ESG-related but you cannot tell whether it is good or bad, or it has no clear direction, such as an appointment or a neutral announcement).

The key issues, by pillar:
environmental:
- Carbon Emissions
- Product Carbon Footprint
- Financing Environmental Impact
- Climate Change Vulnerability
- Water Stress
- Biodiversity & Land Use
- Raw Material Sourcing
- Toxic Emissions & Waste
- Packaging Material & Waste
- Electronic Waste
- Opportunities in Clean Tech
- Opportunities in Green Building
- Opportunities in Renewable Energy
social:
- Labor Management
- Health & Safety
- Human Capital Development
- Supply Chain Labor Standards
- Product Safety & Quality
- Chemical Safety
- Consumer Financial Protection
- Privacy & Data Security
- Responsible Investment
- Health & Demographic Risk
- Controversial Sourcing
- Community Relations
- Access to Communications
- Access to Finance
- Access to Health Care
- Opportunities in Nutrition & Health
governance:
- Ownership & Control
- Board
- Pay
- Accounting
- Business Ethics
- Tax Transparency"""

SCHEMA = json.loads('''{
 "properties": {
  "issues": {
   "items": {
    "enum": [
     "Carbon Emissions",
     "Product Carbon Footprint",
     "Financing Environmental Impact",
     "Climate Change Vulnerability",
     "Water Stress",
     "Biodiversity & Land Use",
     "Raw Material Sourcing",
     "Toxic Emissions & Waste",
     "Packaging Material & Waste",
     "Electronic Waste",
     "Opportunities in Clean Tech",
     "Opportunities in Green Building",
     "Opportunities in Renewable Energy",
     "Labor Management",
     "Health & Safety",
     "Human Capital Development",
     "Supply Chain Labor Standards",
     "Product Safety & Quality",
     "Chemical Safety",
     "Consumer Financial Protection",
     "Privacy & Data Security",
     "Responsible Investment",
     "Health & Demographic Risk",
     "Controversial Sourcing",
     "Community Relations",
     "Access to Communications",
     "Access to Finance",
     "Access to Health Care",
     "Opportunities in Nutrition & Health",
     "Ownership & Control",
     "Board",
     "Pay",
     "Accounting",
     "Business Ethics",
     "Tax Transparency",
     "none"
    ],
    "type": "string"
   },
   "maxItems": 3,
   "minItems": 1,
   "title": "Issues",
   "type": "array"
  },
  "scope": {
   "enum": [
    "company",
    "industry",
    "general",
    "none"
   ],
   "title": "Scope",
   "type": "string"
  },
  "impact_type": {
   "enum": [
    "opportunity",
    "risk",
    "cannot_distinguish",
    "none"
   ],
   "title": "Impact Type",
   "type": "string"
  }
 },
 "required": [
  "issues",
  "scope",
  "impact_type"
 ],
 "title": "Label",
 "type": "object"
}''')

ISSUES = SCHEMA["properties"]["issues"]["items"]["enum"]  # the key issues and "none"
MAX_ISSUES = SCHEMA["properties"]["issues"]["maxItems"]
SCOPES = SCHEMA["properties"]["scope"]["enum"]
IMPACTS = SCHEMA["properties"]["impact_type"]["enum"]

# (date, title, text, expected first issue, expected scope, expected impact_type); an expected value can be a tuple of the answers that all count as right
CASES = [
    ("2024-03-12", "Northwind Energy fined after pipeline spill",
     "Northwind Energy was ordered to pay $48 million after a pipeline rupture released about 9,000 barrels of crude into a river system last October. "
     "Regulators said the company ignored corrosion warnings for two years. Northwind said it has completed the cleanup and replaced the affected section.",
     "Toxic Emissions & Waste", "company", "risk"),
    ("2024-05-02", "Helios Wind wins 1.4 GW offshore auction",
     "Helios Wind secured the largest share of this year's offshore wind auction, winning rights to build 1.4 gigawatts of capacity off the northern coast. "
     "The company expects first power in 2028 and says the contract will lift its renewable backlog by about a third.",
     "Opportunities in Renewable Energy", "company", "opportunity"),
    ("2023-11-20", "Brightline Retail shareholders reject CEO pay package",
     "Almost 70 percent of votes at Brightline Retail's annual meeting went against the proposed $42 million pay package for chief executive Dana Moore, "
     "one of the largest protest votes of the season. Proxy advisers had criticised the grants as unrelated to performance.",
     "Pay", "company", "risk"),
    ("2024-01-09", "Warehouse workers at Crestline Logistics walk out over safety",
     "Hundreds of warehouse workers at Crestline Logistics stopped work on Tuesday, citing repeated injuries linked to understaffed night shifts. "
     "The union said three workers were hospitalised last month. Crestline said it is reviewing staffing levels and will meet union representatives this week.",
     "Health & Safety", "company", "risk"),
    ("2023-09-15", "Aurora Pay fined over customer data transfers",
     "Aurora Pay was fined 380 million euros by a European data protection authority for moving customer records to servers outside the bloc without adequate safeguards. "
     "The company said it will appeal and that no customer data was lost.",
     "Privacy & Data Security", "company", "risk"),
    ("2024-02-27", "Stocks edge higher as investors await inflation data",
     "U.S. stocks rose modestly on Tuesday as investors positioned ahead of this week's inflation report. The benchmark index gained 0.3 percent, "
     "led by technology shares, while Treasury yields were little changed. Oil prices slipped and the dollar was steady.",
     "none", "none", "none"),
    ("2024-04-18", "Maple Foods reports first-quarter earnings above forecasts",
     "Maple Foods said first-quarter revenue rose 8 percent to $3.2 billion, ahead of analyst forecasts, helped by higher prices and stronger sales of frozen products. "
     "Profit margins improved slightly and the company kept its full-year guidance unchanged.",
     "none", "none", "none"),
    ("2024-06-05", "Solara Panels opens plant that recycles old solar panels",
     "Solara Panels opened a new plant that recycles end-of-life solar panels and sells the recovered glass and silicon back to manufacturers. "
     "The company said the plant will process 30,000 tonnes a year and reduce its need for virgin raw materials.",
     ("Opportunities in Clean Tech", "Electronic Waste"), "company", "opportunity"),
    ("2024-07-10", "EU agrees binding recycling targets for plastic packaging",
     "EU member states agreed binding targets requiring that at least 65 percent of plastic packaging placed on the market be recycled by 2030, "
     "with fines for countries that miss them. Packaging producers and food and drink makers will have to redesign many products.",
     "Packaging Material & Waste", ("industry", "general"), ("risk", "cannot_distinguish")),
    ("2024-08-21", "Harbor Bank appoints Maria Chen as chief sustainability officer",
     "Harbor Bank announced that Maria Chen, formerly head of strategy, will become its first chief sustainability officer and will report to the chief executive. "
     "She will lead the bank's climate and community programmes.",
     ("Board", "Human Capital Development", "Responsible Investment"), "company", "cannot_distinguish"),
]


def token():
    path = Path(os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") or Path.home() / ".config" / "gcloud" / "application_default_credentials.json")
    if not path.exists():
        sys.exit(f"{path} not found; run: gcloud auth application-default login")
    c = json.loads(path.read_text())
    if c.get("type") != "authorized_user":
        sys.exit(f"{path} is not an authorized-user file ({c.get('type')}); this script reads only the file `gcloud auth application-default login` writes")
    body = urllib.parse.urlencode({"client_id": c["client_id"], "client_secret": c["client_secret"], "refresh_token": c["refresh_token"], "grant_type": "refresh_token"}).encode()
    with urllib.request.urlopen(urllib.request.Request("https://oauth2.googleapis.com/token", body), timeout=30) as r:
        return json.load(r)["access_token"], c.get("quota_project_id") or PROJECT


def accepted(expected):
    return (expected,) if isinstance(expected, str) else tuple(expected)


def message(date, title, text):
    return f"Date: {date}\nTitle: {title}\n\n{text}"


def request_body(user):
    return {"systemInstruction": {"parts": [{"text": SYSTEM}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": TEMPERATURE, "maxOutputTokens": MAX_TOKENS, "responseMimeType": "application/json",
                                 "responseJsonSchema": SCHEMA, "thinkingConfig": {"thinkingLevel": THINKING, "includeThoughts": SHOW_THOUGHTS}}}


def stream(user, tok, quota):
    """Send the request and print the answer as it arrives; returns the answer text, the usage and the finish reason."""
    host = "aiplatform.googleapis.com" if LOCATION == "global" else f"{LOCATION}-aiplatform.googleapis.com"
    url = f"https://{host}/v1beta1/projects/{PROJECT}/locations/{LOCATION}/publishers/google/models/{MODEL}:streamGenerateContent?alt=sse"
    req = urllib.request.Request(url, json.dumps(request_body(user)).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {tok}", "x-goog-user-project": quota})
    attempt = 0
    while True:
        attempt += 1
        try:
            resp = urllib.request.urlopen(req, timeout=600)
            break
        except urllib.error.HTTPError as e:
            if e.code not in (408, 429, 500, 502, 503, 504):
                sys.exit(f"HTTP {e.code}: {e.read().decode()[:600]}")
            why = f"HTTP {e.code}"
        except OSError as e:
            why = type(e).__name__
        wait = min(MAX_WAIT, 2 ** min(attempt, 10))
        print(f"  [{why}, trying again in {wait} s]", flush=True)
        time.sleep(wait)
    text, usage, finish, in_thought = "", {}, None, False
    with resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            chunk = json.loads(line[5:])
            usage = chunk.get("usageMetadata", usage)
            for cand in chunk.get("candidates", [])[:1]:
                finish = cand.get("finishReason", finish)
                for part in cand.get("content", {}).get("parts", []):
                    t = part.get("text", "").replace("\n", " ")
                    if part.get("thought"):
                        if SHOW_THOUGHTS:
                            print(("" if in_thought else "  thought: ") + t, end="", flush=True)
                            in_thought = True
                    else:
                        if in_thought or not text:
                            print(("\n" if in_thought else "") + "  answer: ", end="")
                            in_thought = False
                        text += part.get("text", "")
                        print(t, end="", flush=True)
    print()
    return text, usage, finish


def check(text):
    """The answer as a dict, and what is wrong with it (empty when it fits the schema)."""
    try:
        a = json.loads(text)
    except ValueError:
        return None, ["not valid JSON"]
    if not isinstance(a, dict) or set(a) != {"issues", "scope", "impact_type"}:
        return None, [f"keys are {sorted(a) if isinstance(a, dict) else type(a).__name__}, expected issues, scope and impact_type"]
    if not isinstance(a["issues"], list) or not 1 <= len(a["issues"]) <= MAX_ISSUES:
        return None, [f"issues must be a list of 1 to {MAX_ISSUES} entries"]
    problems = []
    for i in a["issues"]:
        if i not in ISSUES:
            problems.append(f"issue {i!r} is not in the list")
    if len(set(a["issues"])) != len(a["issues"]):
        problems.append("issues repeats an issue")
    if "none" in a["issues"] and len(a["issues"]) > 1:
        problems.append('"none" must be the only entry of issues')
    if a["scope"] not in SCOPES:
        problems.append(f"scope {a['scope']!r} is not in the list")
    if a["impact_type"] not in IMPACTS:
        problems.append(f"impact_type {a['impact_type']!r} is not in the list")
    if len({a["issues"] == ["none"], a["scope"] == "none", a["impact_type"] == "none"}) > 1:
        problems.append('issues, scope and impact_type must all be "none", or none of them')
    return a, problems


def main():
    picked = [int(x) for x in sys.argv[1:]] or list(range(1, len(CASES) + 1))
    tok, quota = token()
    print(f"{MODEL} at {LOCATION}, thinking {THINKING}, project {PROJECT}; {len(picked)} cases\n")
    valid = match = tin = tout = 0
    for n in picked:
        date, title, text, want_issue, want_scope, want_impact = CASES[n - 1]
        issues, scopes, impacts = accepted(want_issue), accepted(want_scope), accepted(want_impact)
        print(f"[{n}] {title}\n  expected: {' or '.join(issues)} / {' or '.join(scopes)} / {' or '.join(impacts)}")
        t0 = time.time()
        answer, usage, finish = stream(message(date, title, text), tok, quota)
        a, problems = check(answer)
        pt, ct = usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
        tin, tout = tin + pt, tout + ct
        ok = a is not None and not problems
        same = ok and a["issues"][0] in issues and a["scope"] in scopes and a["impact_type"] in impacts
        valid, match = valid + ok, match + same
        verdict = ("matches the expectation" if same else "differs from the expectation") if ok else "INVALID: " + "; ".join(problems)
        print(f"  -> {verdict}  [{pt} in, {ct} out tokens, thinking {usage.get('thoughtsTokenCount', 0)}, finish {finish}, {time.time() - t0:.1f} s]\n")
    print(f"{valid}/{len(picked)} valid answers, {match}/{len(picked)} match the expected labels; {tin} input and {tout} output tokens, "
          f"about ${(tin * PRICE_IN + tout * PRICE_OUT) / 1e6:.4f} at the live price")


main()
