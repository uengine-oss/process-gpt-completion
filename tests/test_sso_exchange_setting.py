"""사내 로그인 교환을 설정으로 켜고 끈다."""
from types import SimpleNamespace

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import process_db_manager as manager
from database import update_tenant_id
from tenant_resolver import resolve_tenant_id

PROXY_KEY = "test-proxy-key-0123456789-abcdefghij"
JWT_SECRET = "test-jwt-secret-with-at-least-32-characters"
IDENTITY = {
    "x-playground-employeeno": "20000001",
    "x-playground-email": "Member@Example.com",
    "x-playground-username": "%ED%99%8D",
    "x-tenant-id": "acme",
}
WITH_KEY = {**IDENTITY, "x-sso-proxy-key": PROXY_KEY}
SETTINGS = (
    "ENV", "SSO_EXCHANGE_ENABLED", "SSO_EXCHANGE_PROXY_KEY", "SSO_EXCHANGE_LOCAL_IDENTITY",
    "LOCAL_SSO_EMPLOYEE_NO", "LOCAL_SSO_EMAIL", "LOCAL_SSO_USERNAME",
)


@pytest.fixture
def provisioned(monkeypatch):
    """계정을 만드는 자리까지 간 신원을 모은다. DB 에는 접속하지 않는다."""
    calls = []

    def ensure_user(identity, tenant_id):
        calls.append(identity)
        return {"id": "user-1", "email": identity["email"], "username": identity["user_name"],
                "role": "user", "is_admin": False}

    for name in SETTINGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SUPABASE_JWT_SECRET", JWT_SECRET)
    monkeypatch.setattr(manager, "_ensure_sso_user", ensure_user)
    monkeypatch.setattr(manager, "_has_supabase_client", lambda: True)
    return calls


@pytest.fixture
def client(provisioned):
    app = FastAPI()

    @app.middleware("http")
    async def tenant(request, call_next):
        await update_tenant_id(resolve_tenant_id(request.headers))
        return await call_next(request)

    manager.add_routes_to_app(app)
    return TestClient(app, follow_redirects=False)


@pytest.fixture
def enabled(monkeypatch, client):
    monkeypatch.setenv("ENV", "production")
    monkeypatch.setenv("SSO_EXCHANGE_ENABLED", "true")
    monkeypatch.setenv("SSO_EXCHANGE_PROXY_KEY", PROXY_KEY)
    return client


def assert_no_token(response, provisioned, status):
    assert response.status_code == 403
    assert response.json() == {"status": status, "message": manager.SSO_EXCHANGE_MESSAGES[status]}
    assert "set-cookie" not in response.headers
    assert provisioned == []


@pytest.mark.parametrize("env", [None, "", "dev", "production"])
@pytest.mark.parametrize("flag", [None, "", "false", "no"])
@pytest.mark.parametrize("method", ["GET", "POST"])
def test_off_by_default(client, provisioned, monkeypatch, env, flag, method):
    if env is not None:
        monkeypatch.setenv("ENV", env)
    if flag is not None:
        monkeypatch.setenv("SSO_EXCHANGE_ENABLED", flag)
    monkeypatch.setenv("SSO_EXCHANGE_PROXY_KEY", PROXY_KEY)
    monkeypatch.setenv("SSO_EXCHANGE_LOCAL_IDENTITY", "true")
    assert_no_token(client.request(method, "/auth/sso/exchange", headers=WITH_KEY), provisioned, "disabled")


@pytest.mark.parametrize("key", [None, "", "   ", "short", "k" * 31, " " * 40])
def test_enabled_without_usable_key_stays_off(enabled, provisioned, monkeypatch, key):
    if key is None:
        monkeypatch.delenv("SSO_EXCHANGE_PROXY_KEY")
    else:
        monkeypatch.setenv("SSO_EXCHANGE_PROXY_KEY", key)
    headers = {**IDENTITY, "x-sso-proxy-key": key or ""}
    assert_no_token(enabled.post("/auth/sso/exchange", headers=headers), provisioned, "disabled")


@pytest.mark.parametrize("key", [None, b"", b"   ", b"wrong", PROXY_KEY[:-1].encode(),
                                 PROXY_KEY.upper().encode(), b"\xff\xfe"])
def test_enabled_with_other_key_is_denied(enabled, provisioned, key):
    headers = dict(IDENTITY)
    if key is not None:
        headers["x-sso-proxy-key"] = key
    assert_no_token(enabled.post("/auth/sso/exchange", headers=headers), provisioned, "denied")


def test_enabled_with_matching_key_signs_in(enabled, provisioned):
    response = enabled.post("/auth/sso/exchange", headers=WITH_KEY)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "authenticated"
    assert body["user"]["email"] == "member@example.com"
    claims = jwt.decode(body["access_token"], JWT_SECRET, algorithms=["HS256"], audience="authenticated")
    assert claims["sub"] == "user-1"
    assert claims["app_metadata"]["tenant_id"] == "acme"
    cookie = response.headers["set-cookie"]
    assert cookie.startswith("access_token=") and "HttpOnly" in cookie and "Secure" in cookie
    assert [identity["employee_no"] for identity in provisioned] == ["20000001"]


@pytest.mark.parametrize("tenant_headers,tenant", [
    ({"x-tenant-id": "other"}, "other"),
    ({"x-forwarded-host": "first.example.com", "x-tenant-id": "other"}, "first"),
    ({}, "localhost"),
])
def test_token_belongs_to_the_resolved_tenant(enabled, tenant_headers, tenant):
    headers = {name: value for name, value in WITH_KEY.items() if name != "x-tenant-id"}
    body = enabled.post("/auth/sso/exchange", headers={**headers, **tenant_headers}).json()
    claims = jwt.decode(body["access_token"], JWT_SECRET, algorithms=["HS256"], audience="authenticated")
    assert body["tenant_id"] == claims["app_metadata"]["tenant_id"] == tenant


def test_non_ascii_key_matches(enabled, monkeypatch):
    key = "열쇠" * 16
    monkeypatch.setenv("SSO_EXCHANGE_PROXY_KEY", key)
    headers = {**IDENTITY, "x-sso-proxy-key": key.encode("utf-8")}
    assert enabled.post("/auth/sso/exchange", headers=headers).status_code == 200


@pytest.mark.parametrize("env,local_identity,expected", [
    (None, None, 401),
    (None, "true", 401),
    ("", "true", 401),
    ("production", "true", 401),
    ("staging", "true", 401),
    ("dev", None, 401),
    ("dev", "false", 401),
    ("dev", "true", 200),
    ("local", "true", 200),
])
def test_local_identity_needs_its_own_setting(enabled, provisioned, monkeypatch, env, local_identity, expected):
    if env is None:
        monkeypatch.delenv("ENV")
    else:
        monkeypatch.setenv("ENV", env)
    if local_identity is not None:
        monkeypatch.setenv("SSO_EXCHANGE_LOCAL_IDENTITY", local_identity)
    response = enabled.post("/auth/sso/exchange", headers={"x-sso-proxy-key": PROXY_KEY})
    assert response.status_code == expected
    assert len(provisioned) == (1 if expected == 200 else 0)


def test_local_identity_still_needs_the_key(enabled, provisioned, monkeypatch):
    monkeypatch.setenv("ENV", "dev")
    monkeypatch.setenv("SSO_EXCHANGE_LOCAL_IDENTITY", "true")
    assert_no_token(enabled.post("/auth/sso/exchange"), provisioned, "denied")


@pytest.mark.parametrize("target,location", [
    ("/auth?redirect=%2Ftodolist", "/auth/login?redirect=%2Ftodolist&sso_status={status}"),
    ("/base/auth/?redirect=%2F", "/base/auth/login?redirect=%2F&sso_status={status}"),
    ("/auth/login", "/auth/login?sso_status={status}"),
    ("/todolist?a=1#top", "/todolist?a=1&sso_status={status}#top"),
])
@pytest.mark.parametrize("status", ["disabled", "denied"])
def test_redirect_continues_to_ordinary_login(enabled, provisioned, monkeypatch, target, location, status):
    if status == "disabled":
        monkeypatch.delenv("SSO_EXCHANGE_ENABLED")
    enabled.cookies.set("access_token", "kept")
    response = enabled.get("/auth/sso/exchange", params={"redirect_to": target}, headers=IDENTITY)
    assert response.status_code == 303
    assert response.headers["location"] == location.format(status=status)
    assert "set-cookie" not in response.headers
    assert provisioned == []


def test_redirect_after_sign_in_keeps_target(enabled):
    response = enabled.get("/auth/sso/exchange", params={"redirect_to": "/auth?redirect=%2Ftodolist"}, headers=WITH_KEY)
    assert response.status_code == 303
    assert response.headers["location"] == "/auth?redirect=%2Ftodolist"
    assert response.headers["set-cookie"].startswith("access_token=")


@pytest.mark.parametrize("target", ["https://example.com", "//example.com", "/\t/example.com", "/\\example.com", "/a\nb"])
def test_redirect_accepts_only_relative_path(client, provisioned, target):
    response = client.get("/auth/sso/exchange", params={"redirect_to": target}, headers=IDENTITY)
    assert response.status_code == 400
    assert "location" not in response.headers


def test_settings_notice_has_no_key(monkeypatch, provisioned, capsys):
    manager.add_routes_to_app(FastAPI())
    assert capsys.readouterr().out == ""
    monkeypatch.setenv("SSO_EXCHANGE_ENABLED", "true")
    monkeypatch.setenv("SSO_EXCHANGE_PROXY_KEY", "tiny-key")
    monkeypatch.setenv("SSO_EXCHANGE_LOCAL_IDENTITY", "true")
    manager.add_routes_to_app(FastAPI())
    notice = capsys.readouterr().out
    assert "SSO_EXCHANGE_PROXY_KEY" in notice and "SSO_EXCHANGE_LOCAL_IDENTITY" in notice
    assert "tiny-key" not in notice


def test_requests_leave_no_key_or_token_in_output(enabled, capsys, caplog):
    caplog.set_level("DEBUG")
    token = enabled.post("/auth/sso/exchange", headers=WITH_KEY).json()["access_token"]
    enabled.post("/auth/sso/exchange", headers={**IDENTITY, "x-sso-proxy-key": "another-key"})
    captured = capsys.readouterr()
    output = captured.out + captured.err + caplog.text
    assert PROXY_KEY not in output and token not in output and "another-key" not in output


def test_role_refresh_does_not_depend_on_the_setting(client, monkeypatch):
    assert client.post("/auth/sso/refresh-role").status_code == 401

    row = {"id": "user-1", "email": "member@example.com", "username": "member", "role": "admin", "is_admin": True}

    class Query:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: self

        def execute(self):
            return SimpleNamespace(data=[row])

    monkeypatch.setattr(manager, "supabase_client_var", SimpleNamespace(get=Query))
    token = jwt.encode({"sub": "user-1", "aud": "authenticated"}, JWT_SECRET, algorithm="HS256")
    response = client.post("/auth/sso/refresh-role", headers={"authorization": f"Bearer {token}"})
    assert response.status_code == 200
    assert response.json()["user"]["role"] == "admin"
