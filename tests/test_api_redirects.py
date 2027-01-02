"""Exercise the API and examiner transports without live credentials or network."""

import io
import urllib.error
import urllib.request
from email.message import Message

import pytest

from stet import client
from stet.exam.fresh import reason


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_authenticated_api_stops_at_redirect(monkeypatch, code):
    seen = []

    def send(self, request):
        seen.append(request)
        assert request.host == "first.invalid"
        headers = Message()
        headers["Location"] = "https://other.invalid/next"
        response = urllib.response.addinfourl(io.BytesIO(b""), headers, request.full_url, code)
        response.msg = "Moved"
        return response

    class Signed:
        def headers(self, *args):
            return {"X-Stet-Sig": "fixture"}

    monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", send)
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {})
    monkeypatch.setenv("STET_API", "https://first.invalid")
    with pytest.raises(client.ApiError) as refused:
        client.request("GET", "/api/v1/me", key=Signed())
    assert refused.value.status == code
    with pytest.raises(urllib.error.HTTPError) as examiner:
        reason.open_api(urllib.request.Request("https://first.invalid/models", headers={"Authorization": "Bearer fixture"}), timeout=10)
    assert examiner.value.code == code
    assert len(seen) == 2
    assert seen[0].get_header("X-stet-sig") == "fixture"
    assert seen[1].get_header("Authorization") == "Bearer fixture"
