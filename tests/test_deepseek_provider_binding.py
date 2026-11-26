import pytest

from app.deepseek_provider_binding import (
    LOOPBACK_ENDPOINT, PUBLIC_GATEWAY_ENDPOINT, ProviderConfigurationError, provider_binding,
)


def test_loopback_is_explicit_default_and_never_sends_configured_key():
    binding = provider_binding({'BBA_DEEPSEEK_API_KEY': 'gv_live_' + 'a' * 24})
    assert binding.provider == 'loopback_8861'
    assert binding.endpoint == LOOPBACK_ENDPOINT
    assert 'Authorization' not in binding.headers()


def test_public_provider_pins_destination_and_hides_key_from_repr():
    key = 'gv_live_' + 'a' * 24
    binding = provider_binding({'BBA_DEEPSEEK_PROVIDER': 'public_gateway',
                                'BBA_DEEPSEEK_API_KEY': key,
                                'LLM_BASE_URL': 'http://untrusted.invalid/'})
    assert binding.provider == 'public_gateway'
    assert binding.endpoint == PUBLIC_GATEWAY_ENDPOINT
    assert binding.headers()['Authorization'] == 'Bearer ' + key
    assert key not in repr(binding)


@pytest.mark.parametrize('env', [
    {'BBA_DEEPSEEK_PROVIDER': 'other'},
    {'BBA_DEEPSEEK_PROVIDER': 'public_gateway'},
    {'BBA_DEEPSEEK_PROVIDER': 'public_gateway', 'BBA_DEEPSEEK_API_KEY': 'gv_live_bad\r\nHeader: x'},
])
def test_invalid_configuration_fails_closed_without_leaking_values(env):
    with pytest.raises(ProviderConfigurationError) as error:
        provider_binding(env)
    assert 'gv_live_' not in str(error.value)
