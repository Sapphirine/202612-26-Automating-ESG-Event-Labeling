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
    kind: str = "news"  # news | prices; only news sources can be staged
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


# Not registered: the ML-ESG gold set. Its English test set is gated on Hugging Face (TheFinAI/en-mlesg, CC BY-NC-ND 4.0, after a form), so it is
# placed by hand in data/raw/mlesg1/ and normalized by `data gold`.
SOURCES: dict[str, Source] = {s.name: s for s in [
    Source(name="fnspid_news", url=FNSPID + "Stock_news/nasdaq_exteral_data.csv", size=23_232_979_597,
           sha256="1a7a3eb8e6b97ec19f286f2cfca3371542bddb272ab1eb8f36e33ad98fa5c4da",
           license="FNSPID license wording is inconsistent across sources; verify",
           note="Main news file; the record count is reported by stage. Only its nasdaq.com part carries tickers. "
                "A third-party audit reports that it contains every record of fnspid_news_all_external"),
    Source(name="fnspid_news_all_external", url=FNSPID + "Stock_news/All_external.csv", size=5_731_397_037,
           sha256="5d4c018036bd82ca821da71b7a9c0c7db3289642e0fc6f897ea69f4a0c5135c3",
           license="see fnspid_news",
           note="Smaller news file; per the same audit a subset of fnspid_news. Optional: only for comparison"),
    Source(name="fnspid_prices", url=FNSPID + "Stock_price/full_history.zip", size=589_525_596,
           sha256="03da4fce7ebea90d5715ba3501773d410ae663b617027b338ef000a9955dab91", kind="prices",
           license="see fnspid_news; prices originate from Yahoo Finance",
           note="Only needed for the optional trading-factor extension"),
]}
