# ADR: 사내 로그인 교환은 설정과 프록시 열쇠를 갖춘 설치에서만 켜진다

## Context

`/auth/sso/exchange` 는 앞단 프록시가 사내 로그인을 마친 뒤 붙인 신원 머리글을 Process GPT 토큰으로 바꾼다. 프록시를 둔 설치에서만 쓴다. 쓰는 설치가 필요한 설정을 한곳에서 갖추고, 나머지 설치에서는 꺼 둔다.

화면은 두 길로 이 주소를 부른다(`process-gpt-vue3` 의 `src/utils/ssoAuth.ts`).

- `exchangeSsoToken()`: `redirect_to` 없이 POST. 2xx 가 아니면 오류를 던지고, 2xx 면 토큰이 있다고 보고 저장한다.
- `redirectToSsoLogin()`: `redirect_to=<기본 경로>/auth?redirect=…` 로 화면을 옮긴다.

## Goals / Non-Goals

- Goals: 기본 꺼짐, 켤 때 프록시 열쇠, 꺼졌을 때 보통 로그인으로 이어짐, 켜는 방법 문서.
- Non-Goals: 회사(테넌트)마다 켜고 끄기, 관리 화면, 다른 로그인 방법, 이미 만든 계정 정리, 화면 코드 변경.

## Decisions

### D1 두 설정이 모두 있어야 켜진다

`SSO_EXCHANGE_ENABLED=true` 와 32자 이상 `SSO_EXCHANGE_PROXY_KEY`. 하나라도 빠지면 꺼진 것으로 다룬다. 고르지 않은 안:

- 열쇠만으로 켜기: 설정이 하나 줄지만, 끄려면 열쇠를 지워야 하고 켰는지가 드러나지 않는다.
- 열쇠가 없으면 서버를 띄우지 않기: 이 기능 하나 때문에 업무 전체가 멈춘다. 대신 띄울 때 기록에 남긴다.

켜짐 값은 이미 있는 `_normalize_bool` 로 읽는다. `true` 만 켜짐이다.

### D2 열쇠는 `X-SSO-Proxy-Key` 머리글로 받는다

`hmac.compare_digest` 로 받은 바이트를 비교한다. 신원 머리글을 읽기 전에 확인한다. 고르지 않은 안: 신원마다 서명하기(프록시마다 서명 코드가 필요해 nginx 설정만으로 붙일 수 없다), 프록시 IP 목록(컨테이너 환경에서 자주 바뀐다).

신원 머리글과 열쇠는 프록시가 정하고, 같은 이름의 머리글은 바꿔 쓰게 설치 문서에 적는다.

### D3 교환하지 못하면 403, 화면 이동이면 로그인 화면으로 303

- `redirect_to` 가 없으면 403 이다. 화면은 2xx 를 토큰이 있는 답으로 읽으므로 200 은 쓰지 않는다.
- `redirect_to` 가 있으면 `sso_status` 를 붙여 돌려보낸다. 이미 있던 `_append_sso_status_to_redirect_target` 을 쓴다.
- 화면의 `/auth` 는 자식 화면이 없는 틀이라 그대로 보내면 빈 화면이다. 그래서 `/auth/login` 으로 바꾼다. 화면을 고치지 않고 이어지는 길이다.
- 쿠키는 건드리지 않는다. 다른 방법으로 로그인한 사람의 로그인이 유지된다.

Supabase 가 설정되지 않은 설치의 답(`supabase_not_configured`)은 전과 같다. 그 설치에는 이어 줄 보통 로그인이 없다. 열쇠가 맞은 뒤의 오류(신원 누락 · 계정 처리 실패)도 전과 같이 오류로 답해 프록시 설정을 고칠 단서를 남긴다.

돌려보내기가 기본 동작이 되므로 `redirect_to` 에 역슬래시와 제어 문자를 받지 않는다.

### D4 로컬 개발의 보기 신원은 별도 설정과 `ENV` 로 명시한다

`SSO_EXCHANGE_LOCAL_IDENTITY=true` 이고 `ENV` 가 `dev` · `development` · `local` · `test` 일 때만 쓴다. 이때도 열쇠는 필요하다. 고르지 않은 안: 별도 설정만 보기(다른 설치로 설정을 옮겼을 때 `ENV` 가 한 번 더 걸러 주지 못한다).

### D5 역할 새로 받기는 그대로 둔다

`/auth/sso/refresh-role` 은 이미 로그인한 사람의 토큰을 확인하고 동작한다. 교환 설정과 관계없다.

### D6 회사는 다른 요청과 같은 기준으로 정한다

`tenant_resolver.py` 의 결과를 그대로 쓴다. 교환만의 회사 머리글을 새로 두면 한 요청에 회사가 둘이 될 수 있다. 요청마다 `main.py` 의 `DBConfigMiddleware` 가 정한 회사를 `subdomain_var` 에 담고, 교환은 그 값을 읽는다. 설정도 머리글도 없으면 다른 요청처럼 `localhost` 다. 회사를 정하는 규칙 자체는 바꾸지 않는다.

### 여러 대 · 여러 사용자

설정은 환경 변수라 모든 서버가 같은 값을 받는다. 서버에 남기는 상태가 없다. 열쇠를 바꾸는 동안 서버마다 값이 다르면 일부 요청이 `denied` 로 답하고 보통 로그인으로 이어진다. 두 열쇠를 함께 받는 기능은 필요해질 때 더한다.

## 그림

### 차례

```mermaid
sequenceDiagram
  participant B as 브라우저
  participant P as 앞단 프록시
  participant S as 교환 주소 [기존에 더함]
  participant D as Supabase
  B->>P: 교환 주소로 이동
  P->>S: 신원 머리글 + 열쇠 [새로]
  alt 꺼짐
    S-->>B: 로그인 화면으로 303 또는 403 disabled [새로]
  else 열쇠가 맞지 않음
    S-->>B: 로그인 화면으로 303 또는 403 denied [새로]
  else 열쇠가 맞음
    S->>D: 계정 찾기 · 만들기
    D-->>S: 사용자
    S-->>B: 토큰과 쿠키
    Note over S: 사번 · 메일이 없으면 계정 처리 전에 401
  end
```

#### 그림 설명

**무엇을 보나**: 교환 요청이 언제 토큰으로 이어지고 언제 보통 로그인으로 이어지는지를 답한다. 가운데 세 갈래를 먼저 본다.

| 이름 | 무엇인가 | 상태 | 실제 이름 |
| --- | --- | --- | --- |
| 브라우저 | Process GPT 화면을 쓰는 사람의 브라우저 | 기존 | `process-gpt-vue3` 의 `ssoAuth.ts` |
| 앞단 프록시 | 사내 로그인을 처리하고 머리글을 붙이는 서버. 설치마다 다르다 | 기존에 더함 | 설치가 정함. 열쇠 머리글을 더한다 |
| 교환 주소 | 설정 · 열쇠를 확인하고 토큰을 내는 곳 | 기존에 더함 | `process_db_manager.py` 의 `exchange_sso_token` |
| Supabase | 계정과 회사 소속을 저장하는 곳 | 기존 | `users` 테이블 · 인증 서비스 |

**흐름과 관계**

1. 브라우저가 교환 주소로 옮기면 프록시가 신원 머리글과 열쇠를 붙여 서버로 넘긴다.
2. 교환이 꺼져 있으면 서버는 곧바로 끝낸다. 돌아갈 주소가 있으면 로그인 화면으로 보내고, 없으면 403 을 준다. Supabase 는 부르지 않는다.
3. 켜져 있어도 열쇠가 맞지 않으면 상태 이름만 `denied` 로 다르고 나머지는 같다.
4. 열쇠가 맞으면 계정을 찾거나 만들고 토큰과 쿠키를 준다. 사번이나 메일이 없으면 계정을 찾기 전에 401 로 끝난다. 이 부분은 전과 같다.

**왜 이렇게**: 확인을 맨 앞에 두어 꺼진 설치에서는 계정 처리까지 가지 않는다(D1 · D2). 실패한 이동은 화면을 고치지 않고 로그인으로 잇는다(D3).

### 구조

```mermaid
classDiagram
  class ExchangeRoute["교환 주소 [기존에 더함]"] {
    exchange_sso_token()
  }
  class ExchangeSettings["교환 설정 [새로]"] {
    _get_sso_exchange_proxy_key()
    _uses_local_sso_identity()
    _report_sso_exchange_settings()
  }
  class KeyCheck["열쇠 확인 [새로]"] {
    _matches_sso_proxy_key()
  }
  class LoginFallback["로그인으로 잇기 [새로]"] {
    _build_sso_unavailable_response()
    _to_login_target()
  }
  class Identity["신원 읽기 [기존에 더함]"] {
    _extract_sso_identity()
  }
  class TenantResolver["회사 정하기 [기존]"] {
    resolve_tenant_id()
  }
  ExchangeRoute --> ExchangeSettings : 켜졌는지
  ExchangeRoute --> KeyCheck : 열쇠가 맞는지
  ExchangeRoute --> LoginFallback : 아니면
  ExchangeRoute --> Identity : 맞으면
  ExchangeRoute --> TenantResolver : 요청의 회사
  Identity --> ExchangeSettings : 보기 신원을 쓰는지
```

#### 그림 설명

**무엇을 보나**: 교환 주소가 무엇에 물어보고 결정하는지를 답한다. 왼쪽 위 「교환 주소」에서 나가는 화살표를 먼저 본다. 상자는 함수 묶음에 붙인 이름이고 실제 클래스는 아니다.

| 이름 | 무엇인가 | 상태 | 실제 이름 |
| --- | --- | --- | --- |
| 교환 주소(ExchangeRoute) | 요청을 받아 차례대로 확인하는 함수 | 기존에 더함 | `process_db_manager.py` 의 `exchange_sso_token` |
| 교환 설정(ExchangeSettings) | 환경 변수를 읽는 함수들 | 새로 | 같은 파일. 그림에서만 붙인 이름 |
| 열쇠 확인(KeyCheck) | 받은 열쇠를 설정과 비교 | 새로 | 같은 파일의 `_matches_sso_proxy_key` |
| 로그인으로 잇기(LoginFallback) | 403 이나 로그인 화면 이동을 만든다 | 새로 | 같은 파일. 그림에서만 붙인 이름 |
| 신원 읽기(Identity) | 머리글에서 사번 · 메일을 읽는다 | 기존에 더함 | 같은 파일의 `_extract_sso_identity` |
| 회사 정하기(TenantResolver) | 요청이 어느 회사 것인지 정한다. 결과를 `main.py` 의 `DBConfigMiddleware` 가 `subdomain_var` 에 담는다 | 기존 | `tenant_resolver.py` |

**흐름과 관계**: 교환 주소는 설정, 열쇠를 차례로 보고, 하나라도 맞지 않으면 「로그인으로 잇기」로 끝낸다. 둘 다 맞으면 요청이 들어올 때 이미 정해 둔 회사(`subdomain_var`)와 신원을 읽는다. 신원 읽기는 빠진 값을 보기 값으로 채울지 설정에 묻는다. 모두 읽기만 하고, 저장은 그 뒤 기존 계정 처리에서 한다.

**왜 이렇게**: 설정을 읽는 자리를 한곳에 모아 「켜짐」의 뜻이 하나가 되게 했다(D1 · D4).

## 배포

서비스나 저장소가 늘지 않아 배포 그림은 두지 않는다. 교환을 쓰지 않는 설치는 바꿀 설정이 없다. 쓰는 설치는 다음을 바꾼다.

- 열쇠: 비밀값 저장소에 두고 서버의 `SSO_EXCHANGE_PROXY_KEY` 와 프록시에 같은 값을 넣는다.
- 서버: `SSO_EXCHANGE_ENABLED=true`.
- 프록시: `X-SSO-Proxy-Key` 와 신원 · 회사 머리글을 정한다.
- 차례: 프록시 → 서버 → 로그인 확인. 자세한 것은 README 「사내 로그인(SSO) 교환」에 있다.

## Risks / Trade-offs

- 이미 쓰던 설치는 설정 없이 올리면 보통 로그인으로 바뀐다. README 에 올리는 차례를 적었다.
- `/auth` → `/auth/login` 규칙은 화면의 경로 이름에 기댄다. 화면이 경로를 바꾸면 함께 고친다.
