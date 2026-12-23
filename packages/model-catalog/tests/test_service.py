from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import pytest
from pydantic import JsonValue, SecretStr

from otter_model_catalog.interfaces import ThinkingLevel
from otter_model_catalog.service import Catalog, CatalogError, catalog, model
from otter_model_stream.conversation import Protocol

KEY = SecretStr("stand-in-key")


@dataclass(frozen=True)
class FakeSummary:
    provider: str
    id: str
    name: str = "A model"
    protocols: tuple[Protocol, ...] = ("chat-completions",)
    reasoning: bool = False
    efforts: tuple[ThinkingLevel, ...] = ()
    tool_call: bool = True
    context: int = 1000
    output: int = 100


class ProviderRefusal(Exception):
    """A fake provider's own error."""


@dataclass
class FakeProvider:
    """A provider: lists its models, and keeps what model() was asked for."""

    id: str
    model_ids: list[str]
    asked: list[dict[str, Any]] = field(default_factory=list)

    def models(self) -> list[FakeSummary]:
        return [FakeSummary(self.id, model_id) for model_id in self.model_ids]

    def model(
        self,
        model: str,
        *,
        protocol: Protocol,
        api_key: SecretStr,
        thinking: ThinkingLevel | None = None,
        overrides: Mapping[str, JsonValue] = {},  # noqa: B006
    ) -> Any:
        self.asked.append({"model": model, "protocol": protocol, "api_key": api_key, "thinking": thinking, "overrides": overrides})
        if model not in self.model_ids:
            raise ProviderRefusal(f"{self.id} has no model {model!r}")
        return f"{self.id}/{model}"


@pytest.fixture
def providers() -> tuple[FakeProvider, FakeProvider]:
    return FakeProvider("zai-coding-plan", ["glm-5.4"]), FakeProvider("openai", ["gpt-6-luna", "gpt-6-sol"])


def test_the_providers_are_listed_in_the_order_given(providers: tuple[FakeProvider, FakeProvider]) -> None:
    assert catalog(list(providers)).providers() == ["zai-coding-plan", "openai"]
    assert catalog(list(reversed(providers))).providers() == ["openai", "zai-coding-plan"]


def test_models_are_each_provider_s_own_summaries(providers: tuple[FakeProvider, FakeProvider]) -> None:
    listed = catalog(list(providers)).models()
    assert [(summary.provider, summary.id) for summary in listed] == [
        ("zai-coding-plan", "glm-5.4"),
        ("openai", "gpt-6-luna"),
        ("openai", "gpt-6-sol"),
    ]
    assert all(isinstance(summary, FakeSummary) for summary in listed)  # passed on as they are


def test_models_of_one_provider(providers: tuple[FakeProvider, FakeProvider]) -> None:
    assert [summary.id for summary in catalog(list(providers)).models("openai")] == ["gpt-6-luna", "gpt-6-sol"]


def test_a_model_is_routed_to_its_provider_with_every_argument(providers: tuple[FakeProvider, FakeProvider]) -> None:
    zai, openai = providers
    built: object = catalog(list(providers)).model(
        "openai", "gpt-6-luna", protocol="chat-completions", api_key=KEY, thinking="low", overrides={"temperature": 0.2}
    )
    assert built == "openai/gpt-6-luna"
    assert zai.asked == []
    assert openai.asked == [
        {"model": "gpt-6-luna", "protocol": "chat-completions", "api_key": KEY, "thinking": "low", "overrides": {"temperature": 0.2}}
    ]


def test_the_component_factory_routes_the_same_way(providers: tuple[FakeProvider, FakeProvider]) -> None:
    zai, _ = providers
    built: object = model(catalog(list(providers)), "zai-coding-plan", "glm-5.4", "anthropic-messages", KEY)
    assert built == "zai-coding-plan/glm-5.4"
    assert zai.asked[-1] == {"model": "glm-5.4", "protocol": "anthropic-messages", "api_key": KEY, "thinking": None, "overrides": {}}


def test_a_provider_s_own_errors_are_passed_on_as_they_are(providers: tuple[FakeProvider, FakeProvider]) -> None:
    with pytest.raises(ProviderRefusal, match="^openai has no model 'gpt-4o'$"):
        catalog(list(providers)).model("openai", "gpt-4o", protocol="chat-completions", api_key=KEY)


def test_an_unknown_provider_is_refused_with_the_nearest(providers: tuple[FakeProvider, FakeProvider]) -> None:
    with pytest.raises(CatalogError) as raised:
        catalog(list(providers)).model("openia", "gpt-6-luna", protocol="chat-completions", api_key=KEY)
    assert str(raised.value) == "the catalog has no provider 'openia'; did you mean 'openai'? It has zai-coding-plan and openai"


@pytest.mark.parametrize(
    ("given", "message"),
    [
        (["openai"], "the catalog has no provider 'anthropic'; it has openai"),
        ([], "the catalog has no provider 'anthropic': it was given none"),
    ],
)
def test_an_unknown_provider_with_nothing_close(given: list[str], message: str) -> None:
    with pytest.raises(CatalogError) as raised:
        Catalog([FakeProvider(provider_id, []) for provider_id in given]).models("anthropic")
    assert str(raised.value) == message


def test_two_providers_with_one_id_are_refused() -> None:
    with pytest.raises(CatalogError, match="^the catalog was given two providers with the id 'openai'$"):
        catalog([FakeProvider("openai", []), FakeProvider("openai", ["x"])])


def test_a_provider_by_id(providers: tuple[FakeProvider, FakeProvider]) -> None:
    assert catalog(list(providers)).provider("openai") is providers[1]
