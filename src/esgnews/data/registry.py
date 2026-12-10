"""Registry of data sources. Re-check each license yourself before using or redistributing anything."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict

from ..paths import RAW

# Pinned Hugging Face revision: the row indices of third-party correction files (e.g. the FNSPID audit) refer to it.
FNSPID = "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/bf9189c/"


class Source(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    url: str
    size: int  # bytes; checked against the server before downloading
    sha256: str  # checked after downloading
    license: str = ""
    note: str = ""

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[1]

    @property
    def raw_dir(self) -> Path:
        return RAW / self.name

    @property
    def path(self) -> Path:
        return self.raw_dir / self.filename


# Not registered: the gold sets. The ML-ESG English test set is gated on Hugging Face (TheFinAI/en-mlesg, CC BY-NC-ND 4.0, after a form) and the ESG-FTSE corpus is
# one small file on GitHub; `data download` fetches them into data/raw/<set>/ and `data gold` normalizes them (see gold.py).
GOLD_SETS = ("mlesg1", "esgftse")
# The data sets the student learns from: the sample drawn from FNSPID, and the Alpaca sample drawn from the Alpaca news archive (alpaca.py); both are files of data/samples/ in the same columns.
SAMPLE_SETS = ("sample", "alpaca")
SOURCES: dict[str, Source] = {s.name: s for s in [
    Source(name="fnspid_news", url=FNSPID + "Stock_news/nasdaq_exteral_data.csv", size=23_232_979_597,
           sha256="1a7a3eb8e6b97ec19f286f2cfca3371542bddb272ab1eb8f36e33ad98fa5c4da",
           license="FNSPID license wording is inconsistent across sources; verify",
           note="Main news file; the record count is reported by stage. Only its nasdaq.com part carries tickers. "
                "A third-party audit reports that it contains every record of the smaller All_external.csv of the same repository"),
]}
