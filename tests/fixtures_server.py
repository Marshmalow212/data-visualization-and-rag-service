"""Throwaway local server serving a 5-entry arXiv-style Atom feed, for
exercising the real ingestion HTTP path without depending on arXiv's
live availability. Not part of the application; used for manual testing only.
"""
from http.server import BaseHTTPRequestHandler, HTTPServer

FEED_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <opensearch:totalResults>5</opensearch:totalResults>
  <opensearch:startIndex>0</opensearch:startIndex>
  <opensearch:itemsPerPage>5</opensearch:itemsPerPage>
  {entries}
</feed>
"""

ENTRY_TEMPLATE = """
  <entry>
    <id>http://arxiv.org/abs/2101.0000{n}v1</id>
    <title>Test Paper Number {n}</title>
    <summary>This is the abstract for test paper number {n}, about AI.</summary>
    <published>2021-01-0{n}T00:00:00Z</published>
    <updated>2021-01-0{n}T00:00:00Z</updated>
    <author><name>Author {n}</name></author>
    <author><name>Coauthor {n}</name></author>
    <category term="cs.AI" scheme="http://arxiv.org/schemas/atom"/>
    <arxiv:primary_category term="cs.AI" scheme="http://arxiv.org/schemas/atom"/>
    <link title="pdf" href="http://arxiv.org/pdf/2101.0000{n}v1" rel="related"/>
  </entry>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        entries = "".join(ENTRY_TEMPLATE.format(n=i) for i in range(1, 6))
        body = FEED_TEMPLATE.format(entries=entries).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/atom+xml")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", 9999), Handler)
    server.serve_forever()
