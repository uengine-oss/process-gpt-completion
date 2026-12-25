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

