# 기록 — engine-actor-from-login

## 한 일

- 2026-12-27 엔진을 부르는 곳을 저장소마다 원격의 기본 가지로 읽어 정리했다. 결과는 design.md 「부르는 곳과 새 기준」에 있다.
- 스펙 초안 · 설계 · 할 일을 썼다. 구현은 승인 뒤에 한다.
- 설계 검토용 초안 PR: https://github.com/uengine-oss/process-gpt-completion/pull/12

## 하지 않은 것

- 코드 변경, 운영에 요청을 보내 확인하는 일, 데이터베이스 접속.

## 검증 파일

`verify.md` 는 커밋하지 않고 작업 트리에만 둔다. 판정은 아래 「검증」 줄에 있다.

## 검증
- 검증 · 2026-12-27 16:07 · 단계 A+B · 고칠 것 6 · 물을 것 1 → 계획 검토 change — 세 승인(proposal · spec · design) 전에는 구현하지 않음 · 원칙 13개 · 어긋남 P2(초안), P3(초안), P4(초안) (verify.md)
- 검증 · 2026-12-27 16:13 · 단계 A+B · 고칠 것 2 · 물을 것 0 → 계획 검토 change — 세 승인(proposal · spec · design) 전에는 구현하지 않음 · 원칙 13개 · 어긋남 P2(초안), P4(초안), P9(초안) (verify.md)
- 검증 · 2026-12-27 16:16 · 단계 A+B · 통과 · 원칙 13개 (verify.md)
- 검증 · 2026-12-27 16:19 · 단계 A+B · 통과 · 원칙 13개 (verify.md)
- 검증 · 2026-12-27 16:21 · 단계 A+B · 고칠 것 0 · 물을 것 1 → 계획 검토 change — 세 승인(proposal · spec · design) 전에는 구현하지 않음 · 원칙 13개 (verify.md)
- 검증 · 2026-12-27 16:23 · 단계 A+B · 고칠 것 1 · 물을 것 0 → 계획 검토 change — 세 승인(proposal · spec · design) 전에는 구현하지 않음 · 원칙 13개 (verify.md)
- 검증 · 2026-12-27 16:26 · 단계 A+B · 고칠 것 1 · 물을 것 0 → 계획 검토 change — 세 승인(proposal · spec · design) 전에는 구현하지 않음 · 원칙 13개 (verify.md)
- 검증 · 2026-12-27 16:28 · 단계 A+B · 고칠 것 1 · 물을 것 0 → 계획 검토 change — 세 승인(proposal · spec · design) 전에는 구현하지 않음 · 원칙 13개 (verify.md)
- 검증 · 2026-12-27 16:30 · 단계 A+B · 통과 · 원칙 13개 (verify.md)
- 검증 · 2026-12-27 16:33 · 단계 A+B · 통과 · 원칙 13개 (verify.md)
- 검증 · 2026-12-27 16:38 · 단계 A+B · 고칠 것 1 · 물을 것 0 → 계획 검토 change — 세 승인(proposal · spec · design) 전에는 구현하지 않음 · 원칙 13개 · 어긋남 P9(초안) (verify.md)
- 검증 · 2026-12-27 16:41 · 단계 A+B · 통과 · 원칙 13개 (verify.md)
