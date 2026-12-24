from html.parser import HTMLParser
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data"


class JobDescriptionParser(HTMLParser):
    BREAK_TAGS = {
        "br", "div", "h1", "h2", "h3", "h4", "h5", "h6",
        "li", "p", "td", "tr",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden_depth += 1
        elif tag in self.BREAK_TAGS:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.hidden_depth:
            self.hidden_depth -= 1
        elif tag in self.BREAK_TAGS:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.hidden_depth:
            self.parts.append(data)


def clean_description(html):
    parser = JobDescriptionParser()
    parser.feed(html)
    parser.close()
    return " ".join("".join(parser.parts).split())


def main():
    jobs = pd.read_csv(DATA_DIR / "jobs.csv")
    jobs["description_text"] = jobs["description"].fillna("").map(clean_description)
    output = DATA_DIR / "jobs_clean.csv"
    jobs.to_csv(output, index=False, encoding="utf-8")

    nonempty = jobs["description_text"].ne("").sum()
    print(f"Saved {len(jobs)} jobs to {output}")
    print(f"Non-empty descriptions: {nonempty}/{len(jobs)}")


if __name__ == "__main__":
    main()