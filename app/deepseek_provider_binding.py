"""Explicit, fixed-destination DeepSeek provider binding.

Secrets are supplied by the parent process and never included in the binding's
representation or in error messages. Network callers must disable redirects.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
import re
import urllib.request
from typing import Mapping

LOOPBACK_ENDPOINT = 'http://127.0.0.1:8861/v1/chat/completions'
PUBLIC_GATEWAY_ENDPOINT = 'http://112.111.7.91:7980/deepseek/v1/chat/completions'
PROVIDER_IDS = frozenset({'loopback_8861', 'public_gateway'})
_KEY = re.compile(r'gv_live_[A-Za-z0-9_-]{16,256}\Z', re.ASCII)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def build_direct_opener():
    """Opener for the fixed DeepSeek endpoint.

    Never follows a redirect and never adopts a system/environment HTTP proxy:
    the provider contract requires the request to go directly to the configured
    destination so the recorded provider identity matches the actual peer.
    """
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


class ProviderConfigurationError(ValueError):
    pass


@dataclass(frozen=True)
class ProviderBinding:
    provider: str
    endpoint: str
    _key: str = field(default='', repr=False, compare=False)

    def headers(self) -> dict[str, str]:
        result = {'Content-Type': 'application/json', 'Accept': 'application/json'}
        if self._key:
            result['Authorization'] = 'Bearer ' + self._key
        return result


def provider_binding(environ: Mapping[str, str] | None = None) -> ProviderBinding:
    env = os.environ if environ is None else environ
    mode = env.get('BBA_DEEPSEEK_PROVIDER', 'loopback_8861')
    if mode == 'loopback_8861':
        return ProviderBinding('loopback_8861', LOOPBACK_ENDPOINT)
    if mode != 'public_gateway':
        raise ProviderConfigurationError('deepseek_provider_configuration_invalid')
    key = env.get('BBA_DEEPSEEK_API_KEY', '')
    if not isinstance(key, str) or not _KEY.fullmatch(key):
        raise ProviderConfigurationError('deepseek_provider_credential_unavailable')
    return ProviderBinding('public_gateway', PUBLIC_GATEWAY_ENDPOINT, key)
