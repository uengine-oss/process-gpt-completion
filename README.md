> **전체 설치 및 실행 방법은 메인 프로젝트를 참고하세요:** [ProcessGPT](https://github.com/uengine-oss/process-gpt)

# process-gpt-completion

## Environment Setup

Before running the project, you need to set up environment variables.

```
# Copy .env.example to create .env file
cp .env.example .env

# Edit .env file with your actual values
# - OPENAI_API_KEY: Your OpenAI API key
# - SUPABASE_URL, SUPABASE_KEY: Your Supabase configuration. SUPABASE_KEY should be a Service Role key
# - Other required environment variables
```

## Install Dev Env (using uv)
```
supabase start

uv venv .venv
uv pip install -r requirements.txt

# Mac/Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate

uv run main.py
```

## Polling Service  (using uv)

The polling service handles workitem polling and processing. See `polling_service/README.md` for detailed setup and deployment instructions.

```
cd polling_service
uv venv .venv
uv pip install -r requirements.txt

# Mac/Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate

uv run main.py
```

## Supabase 접속
```
http://localhost:54323
```

## 사내 로그인(SSO) 교환

앞단 프록시에서 사내 로그인을 마친 사용자를 Process GPT 토큰으로 바꿔 주는 기능(`/auth/sso/exchange`)이다. 기본은 꺼짐이고, 쓰는 설치만 켠다.

### 켜는 방법

1. 열쇠를 만든다. 32자 이상이어야 한다.

   ```
   openssl rand -hex 32
   ```

2. 서버에 설정을 넣고 다시 띄운다. 열쇠는 비밀값 저장소(k8s Secret 등)에 둔다.

   | 설정 | 값 |
   | --- | --- |
   | `SSO_EXCHANGE_ENABLED` | `true` 일 때만 켜진다 |
   | `SSO_EXCHANGE_PROXY_KEY` | 프록시와 함께 쓰는 열쇠. 비었거나 32자보다 짧으면 켜지지 않고, 서버를 띄울 때 까닭을 기록에 남긴다 |

   토큰은 다른 로그인과 같은 `SUPABASE_JWT_SECRET` 으로 서명한다. 이 값도 있어야 한다. 운영 설치는 `ENV=production` 을 적는다. 그래야 로그인 쿠키에 `Secure` 가 붙는다.

3. 프록시가 `/auth/sso/exchange` 요청에 아래 머리글을 붙이게 한다. 값은 모두 프록시가 정한다. 같은 이름의 머리글이 이미 있으면 덧붙이지 말고 바꾸고, 값이 없는 항목은 지운다.

   | 머리글 | 값 |
   | --- | --- |
   | `X-SSO-Proxy-Key` | `SSO_EXCHANGE_PROXY_KEY` 와 같은 값 |
   | `X-Playground-EmployeeNo` | 사번(필수) |
   | `X-Playground-Email` | 메일(필수) |
   | `X-Playground-Username` | 이름(URL 인코딩) |
   | `X-Playground-Org-Code` | 조직 코드 |
   | `X-Playground-Org-Name` | 조직 이름(URL 인코딩) |

   로그인할 회사(테넌트)는 신원 머리글이 아니라 서버가 다른 요청에서 쓰는 것과 같은 기준으로 정한다. 회사가 하나인 설치는 `DEFAULT_TENANT_ID` 를 적는다. 적지 않으면 프록시가 정한 `X-Forwarded-Host`(없으면 `X-Tenant-Id`)의 첫 마디를 쓴다. 둘 다 없으면 `localhost` 다. 이 두 머리글도 프록시가 정한다.

   nginx 라면 `proxy_set_header` 가 같은 이름의 머리글을 바꿔 준다.

### 응답

| 상태 | `redirect_to` 가 없을 때 | `redirect_to` 가 있을 때 |
| --- | --- | --- |
| 꺼짐 | 403 `{"status": "disabled"}` | 303, `sso_status=disabled` 를 붙여 돌려보냄 |
| 열쇠가 다르거나 없음 | 403 `{"status": "denied"}` | 303, `sso_status=denied` 를 붙여 돌려보냄 |
| 로그인됨 | 200, 토큰과 쿠키 | 303, 쿠키와 함께 그 주소로 |

위 두 줄에서는 토큰을 내지 않고 기존 로그인 쿠키도 그대로 둔다. `redirect_to` 가 화면의 `/auth` 이면 로그인 화면 `/auth/login` 으로 보낸다.

### 이미 쓰던 설치를 올릴 때

기본이 꺼짐이므로, 설정 없이 올리면 사내 로그인 대신 보통 로그인 화면이 나온다. 다음 차례로 올린다.

1. 열쇠를 만들어 프록시에 `X-SSO-Proxy-Key` 를 먼저 넣는다.
2. 서버에 `SSO_EXCHANGE_ENABLED=true` 와 `SSO_EXCHANGE_PROXY_KEY` 를 넣고 새 버전을 올린다.
3. 사내 로그인으로 한 번 들어가 확인한다.

이미 만들어진 계정과 권한은 그대로다. 이미 로그인한 사람의 토큰은 이 설정의 영향을 받지 않는다. 열쇠를 바꿀 때는 프록시와 서버를 함께 바꾼다.

### 로컬 개발

프록시 없이 시험하려면 위 설정에 `SSO_EXCHANGE_LOCAL_IDENTITY=true` 를 더하고 `ENV` 를 `dev`(또는 `development` · `local` · `test`)로 적는다. 빠진 신원 값을 `LOCAL_SSO_EMPLOYEE_NO` · `LOCAL_SSO_EMAIL` · `LOCAL_SSO_USERNAME` · `LOCAL_SSO_ORG_CODE` · `LOCAL_SSO_ORG_NAME` 또는 정해 둔 보기 값으로 채운다. 열쇠 머리글은 이때도 필요하다.

```
http POST localhost:8000/auth/sso/exchange X-SSO-Proxy-Key:$SSO_EXCHANGE_PROXY_KEY
```

# API Test

```
http POST localhost:8000/complete \
  Content-Type:application/json \
  input:='{
    "process_definition_id": "contest_submission_evaluation",
    "process_instance_id": "new",
    "email": "help@uengine.org",
    "role_mappings": [
      {
        "name": "참가자",
        "endpoint": "help@uengine.org",
        "resolutionRule": "공모전 참가자 이메일로 식별"
      },
      {
        "name": "평가담당자",
        "endpoint": "help@uengine.org",
        "resolutionRule": "프로세스 내 지정"
      }
    ],
    "answer": "새로운 아이디어를 공모전에 제출하겠습니다. 아이디어명: AI 기반 업무 자동화 솔루션, 제출자: 홍길동, 설명: 인공지능을 활용하여 반복적인 업무를 자동화하는 혁신적인 솔루션입니다.",
    "chat_room_id": "contest_submission_evaluation.uuid-1234-5678",
    "form_values": {
      "customer_email": "help@uengine.org",
      "idea_name": "AI 기반 업무 자동화 솔루션",
      "submitter_name": "홍길동",
      "idea_description": "인공지능을 활용하여 반복적인 업무를 자동화하고 효율성을 극대화하는 혁신적인 솔루션입니다. 기존 수작업으로 처리되던 업무들을 AI가 학습하고 자동으로 처리할 수 있도록 지원합니다."
    }
  }'
```

### 건 이름 (change `instance-semantic-naming`)

건 이름은 이름 짓기 한 단계(`polling_service/semantic_naming.py`)가 짓는다.

- 시작할 때 이름은 정의 이름이다. 이것은 자리 표시다.
- 단계가 제출될 때마다(사람 · 에이전트 단계) 지금 이름을 본다. 이름이 비었거나 기계적인 값이면 그 제출 값으로 「<프로세스> · <입력 요약>」을 짓는다. 기계적인 값은 정의 이름 · 정의 id · 인스턴스 id · uuid · 옛 「<정의>_<uuid>」 같은 것이다.
- AI 가 이름을 못 지으면 자리 표시를 그대로 두고 다음 제출에서 다시 짓는다.

`/complete` · `/initiate` 의 `input.name_language`

- 값은 `ko`(기본) 또는 `en` 이다.
- 이 이름 언어는 건 변수 `__name_language` 에 남는다. 그 건의 이름은 이 언어로 지어진다. 하위 건은 이 값을 물려받는다.

```
http POST localhost:8000/generate-name kind=instance process_name="견적 요청" language=ko \
  source:='{"subject":"금형 40벌 견적"}'
# → {"name": "견적 요청 · 금형 40벌", "generated": true}
```

`/generate-name` 이 받는 값

- `kind`: `chat` · `instance`
- `source`: 이름을 지을 입력
- `process_name`
- `language`: `ko` · `en`
- `pattern`: 정의의 `instanceNamePattern`
- `context`: 형식이 부를 값. 예 `{"instance.instanceId": "…"}`

`/generate-name` 의 답

- `generated` 는 모델이 지었는지를 알려 준다.
- 모델이 못 지었으면 `name` 에 예전 대체 이름을 담고 `generated: false` 를 준다.

## Old API

```
INST_ID=$(http :8000/complete/invoke input[process_instance_id]="new" input[process_definition_id]="company_entrance" | python3 -c "import sys, json; print(json.loads(json.loads(sys.stdin.read())['output'])['instanceId'])")
echo $INST_ID
http :8000/complete/invoke input[answer]="지원분야는 SW engineer" input[process_instance_id]="$INST_ID" input[activity_id]="congrate" # 400  error
http :8000/complete/invoke input[answer]="지원분야는 SW engineer" input[process_instance_id]="invalid instance id" input[activity_id]="registration"  # 404 error
http :8000/complete/invoke input[answer]="지원분야는 SW engineer" input[process_instance_id]="$INST_ID" input[activity_id]="registration"  | python3 -c "import sys, json; print(json.loads(json.loads(sys.stdin.read())['output'])['nextActivities'])" 
# next activity id should be 'nextMail'
http :8000/complete/invoke input[answer]="no comment" input[process_instance_id]="$INST_ID" input[activity_id]="nextMail"


# 입사지원2: 입사 지원서 이미지 파일을 기반으로한: 
INST_ID=$(http :8000/complete/invoke input[process_instance_id]="new" input[process_definition_id]="company_entrance" | python3 -c "import sys, json; print(json.loads(json.loads(sys.stdin.read())['output'])['instanceId'])")
echo $INST_ID

http :8000/vision-complete/invoke input[answer]="세부 지원사항은 지원서에 확인해주십시오" input[process_instance_id]="$INST_ID" input[activity_id]="registration" 


# vacation use process
INST_ID=$(http :8000/complete/invoke input[process_instance_id]="new" input[process_definition_id]="vacation_request" input[answer]="The total number of vacation days requested is 5, starting from February 5, 2024, to February 10, 2024, for the reason of travel" | python3 -c "import sys, json; print(json.loads(json.loads(sys.stdin.read())['output'])['instanceId'])")
echo $INST_ID
http :8000/complete/invoke input[answer]="승인합니다" input[process_instance_id]="$INST_ID" input[activity_id]="manager_approval" # 400  error

# vacation addition process
INST_ID=$(http :8000/complete/invoke input[process_instance_id]="new" input[process_definition_id]="vacation_addition" input[answer]="5일간 휴가를 추가합니다" | python3 -c "import sys, json; print(json.loads(json.loads(sys.stdin.read())['output'])['instanceId'])")
echo $INST_ID
http :8000/complete/invoke input[answer]="승인합니다" input[process_instance_id]="$INST_ID" input[activity_id]="manager_approval" # 400  error
```



## Setting VSCode Debug Env
- Press Cmd+P to open search box and Enter ">" to select ">Python Interpreter" and set the right environment.
- Open main.py and Set breakpoints on main.py at some line to stop the execution:

```
def combine_input_with_process_definition(input):
    # 프로세스 인스턴스를 DB에서 검색
    
    process_instance_id = input.get('process_instance_id')  # 'process_instance_id' 키에 대한 접근 추가
>>    activity_id = input.get('activity_id')  <<< DEBUG POINT

```

- Switch to the Debug perspective 
- Press the Run button with the option "Python: Current File" (don't forget to leave the main.py file opened and the editor tab selected)

- You may face some dependency error or OPENAI_API_KEY related error. When it comes to you, do these:
```
# firstly Ctrl+C to stop the current debug session inside the terminal the debugger runs
# insert these commands:
source .venv/bin/activate   # uv sync 로 만든 가상환경 (예전 pipenv shell 대체)
export OPENAI_API_KEY=sk-...
# Try to run the debugger again (Cmd+Shift+D to swith to the Debug perspective and just press enter)
```

