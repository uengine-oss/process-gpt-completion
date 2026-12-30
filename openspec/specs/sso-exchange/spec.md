# sso-exchange Specification

## Purpose
TBD - created by archiving change sso-exchange-setting. Update Purpose after archive.
## Requirements
### Requirement: 사내 로그인 교환은 설정으로 켠 설치에서만 동작한다

시스템은 `SSO_EXCHANGE_ENABLED` 가 `true` 이고 `SSO_EXCHANGE_PROXY_KEY` 가 32자 이상일 때만 사내 로그인 교환(`/auth/sso/exchange`)을 켜야 한다(SHALL). 기본은 꺼짐이다. `ENV` 값이나 그 부재는 켜짐에 영향을 주지 않는다. 꺼져 있으면 토큰을 내지 않고, 계정을 만들거나 고치지 않으며, 기존 로그인 쿠키를 바꾸지 않는다(MUST NOT).

켜기만 하고 열쇠가 쓸 수 없는 값이면 꺼진 것으로 다루고, 서버를 띄울 때 까닭을 기록에 한 번 남긴다. 서버의 다른 기능은 그대로 동작한다.

#### Scenario: 설정이 없는 설치
- **GIVEN** 교환 설정이 없다
- **WHEN** 신원 머리글을 갖춘 교환 요청이 `redirect_to` 없이 온다
- **THEN** 403 과 `status: disabled` 를 돌려주고, 토큰 · 쿠키 · 계정 변경이 없다

#### Scenario: 열쇠 없이 켠 설치
- **GIVEN** `SSO_EXCHANGE_ENABLED=true` 이고 열쇠가 비었거나 32자보다 짧다
- **WHEN** 교환 요청이 온다
- **THEN** 꺼진 설치와 같은 답을 돌려준다
- **AND** 서버를 띄울 때 남긴 기록에 설정 이름은 있고 열쇠 값은 없다

### Requirement: 켜진 교환은 프록시와 함께 쓰는 열쇠를 확인한다

시스템은 켜진 교환 요청의 `X-SSO-Proxy-Key` 머리글이 `SSO_EXCHANGE_PROXY_KEY` 와 같을 때만 신원 머리글을 읽고 토큰을 내야 한다(SHALL). 비교는 걸리는 시간이 값에 따라 달라지지 않는 방법으로 한다. 열쇠와 토큰은 기록에 남기지 않는다(MUST NOT).

#### Scenario: 열쇠가 맞는다
- **GIVEN** 교환이 켜져 있다
- **WHEN** 맞는 열쇠와 사번 · 메일을 담은 요청이 온다
- **THEN** 그 사용자의 토큰을 돌려주고 로그인 쿠키를 놓는다

#### Scenario: 열쇠가 다르거나 없거나 비었다
- **GIVEN** 교환이 켜져 있다
- **WHEN** 열쇠 머리글이 다르거나 없거나 빈 요청이 `redirect_to` 없이 온다
- **THEN** 403 과 `status: denied` 를 돌려주고, 토큰 · 쿠키 · 계정 변경이 없다

### Requirement: 교환은 서버가 정한 회사의 계정으로만 로그인시킨다

시스템은 다른 요청과 같은 기준으로 정한 회사(테넌트)의 계정을 쓰고, 토큰에 그 회사를 적어야 한다(SHALL). 기준은 `DEFAULT_TENANT_ID` 이고, 없으면 프록시가 정한 `X-Forwarded-Host`, 그다음 `X-Tenant-Id` 다. 신원 머리글로 회사를 고르지 않는다. 설정도 머리글도 없으면 다른 요청처럼 `localhost` 로 정해진다.

#### Scenario: 회사가 정해진 요청
- **GIVEN** 교환이 켜져 있고 요청의 회사가 `acme` 로 정해졌다
- **WHEN** 맞는 열쇠와 신원을 담은 요청이 온다
- **THEN** 토큰의 회사가 `acme` 다

#### Scenario: 회사 설정도 머리글도 없는 요청
- **GIVEN** 교환이 켜져 있고 `DEFAULT_TENANT_ID` 가 없다
- **WHEN** 회사 머리글 없이 맞는 열쇠와 신원을 담은 요청이 온다
- **THEN** 토큰의 회사가 `localhost` 다

### Requirement: 교환이 꺼졌거나 열쇠가 맞지 않는 화면 이동은 보통 로그인으로 이어진다

시스템은 교환이 꺼졌거나 열쇠가 맞지 않는 요청에 `redirect_to` 가 있으면 그 주소에 `sso_status`(`disabled` · `denied`)를 붙여 303 으로 돌려보내야 한다(SHALL). `redirect_to` 의 경로가 화면의 `/auth` 로 끝나면 그 아래 로그인 화면 `/auth/login` 으로 보낸다. 나머지 질의 값은 그대로 둔다. `redirect_to` 는 `/` 로 시작하는 상대 경로만 받고, 역슬래시나 제어 문자가 있으면 400 으로 답한다.

#### Scenario: 꺼진 설치에서 화면이 교환 주소로 이동한다
- **GIVEN** 교환이 꺼져 있다
- **WHEN** `redirect_to=/auth?redirect=%2Ftodolist` 로 온다
- **THEN** `/auth/login?redirect=%2Ftodolist&sso_status=disabled` 로 돌려보내고 쿠키를 바꾸지 않는다

#### Scenario: 상대 경로가 아닌 redirect_to
- **WHEN** `redirect_to` 가 `//example.com` 이거나 제어 문자를 담고 있다
- **THEN** 400 으로 답하고 이동시키지 않는다

### Requirement: 역할 새로 받기는 교환 설정과 관계없이 동작한다

시스템은 교환이 꺼져 있어도 로그인한 사람의 `/auth/sso/refresh-role` 요청을 전과 같이 처리해야 한다(SHALL). 로그인하지 않은 요청은 401 로 답한다.

#### Scenario: 교환이 꺼진 설치에서 로그인한 사람이 부른다
- **GIVEN** 교환이 꺼져 있고 사용자가 로그인해 있다
- **WHEN** `/auth/sso/refresh-role` 을 부른다
- **THEN** 지금 역할을 담은 토큰을 돌려준다

#### Scenario: 교환이 꺼진 설치에서 로그인 없이 부른다
- **WHEN** 로그인 토큰 없이 `/auth/sso/refresh-role` 을 부른다
- **THEN** 교환 설정과 관계없이 401 로 답한다

### Requirement: 로컬 개발의 보기 신원은 따로 켠다

시스템은 교환이 켜져 있고 열쇠가 맞으며, `SSO_EXCHANGE_LOCAL_IDENTITY` 가 `true` 이고 `ENV` 가 `dev` · `development` · `local` · `test` 가운데 하나일 때만 빠진 신원 값을 보기 값으로 채워야 한다(SHALL). `ENV` 가 비었거나 다른 값이면 채우지 않는다(MUST NOT).

#### Scenario: 로컬 개발에서 명시해 켠다
- **GIVEN** 교환이 켜져 있고 `ENV=dev`, `SSO_EXCHANGE_LOCAL_IDENTITY=true` 다
- **WHEN** 맞는 열쇠만 담은 요청이 온다
- **THEN** 보기 사용자로 로그인된다

#### Scenario: ENV 가 없다
- **GIVEN** 교환이 켜져 있고 `SSO_EXCHANGE_LOCAL_IDENTITY=true` 이며 `ENV` 가 없다
- **WHEN** 맞는 열쇠만 담은 요청이 온다
- **THEN** 사번이 필요하다는 401 로 답한다

