"""Send API credentials only to the endpoint selected for this request."""

import urllib.request


class _Direct(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        # urllib reports the original 3xx as HTTPError to the caller.
        return None


def open_api(request: urllib.request.Request, *, timeout: float):
    """Keep anonymous download redirects. Refuse to replay a signature or bearer."""
    if any(name.lower() == "authorization" or name.lower().startswith("x-stet-") for name, _ in request.header_items()):
        return urllib.request.build_opener(_Direct()).open(request, timeout=timeout)
    return urllib.request.urlopen(request, timeout=timeout)
