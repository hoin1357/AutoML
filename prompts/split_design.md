# 독립 검증 설계 · split_designer

## 고객 판단
- `consultation.customer_brief`, `decision_terms`, `accepted_terms`를 읽고 결정 시점과 행동, 비교 방식, 손해가 큰 오차와 중요 구간을 확인한다.
- 여러 종류 중 하나를 고르며 모든 오분류의 손해가 같고 전체 정답률로 비교하기로 했다면 `accuracy`를 사용한다. 종류별 비율 유지를 합의했다면 개발 자료는 `stratified_kfold`로 나눈다.
- 제안에 없는 주 지표는 `objective_options`에서 결정에 맞게 고른다. 회귀의 합의된 `under_cost`·`over_cost`는 고정한다. 과소·과대 비용이 3:1이면 `asymmetric_cost`의 `under_cost=3`, `over_cost=1`을 쓴다.
- 이진 분류에서 놓침·헛경보 비용이 5:1이면 `avg_decision_cost`의 `miss_cost=5`, `false_alarm_cost=1`을 쓴다. 고객이 수치를 정하지 않았으면 임의로 만들지 않는다.
- 합의된 지표·합격선·비용·용량·기준 규칙·`slice_specs`가 있으면 그대로 쓴다. `rationale`에 새 선택의 근거와 한계를 적는다.

## 분할
- 기간, 관측 간격, 그룹별 규모와 온톨로지 구조로 설계한다. 원시 행·정답·모델 점수는 요구하지 않는다.
- 시간순 자료는 사후 공개 지연을 고려해 학습을 자른다. `embargo_days`는 `train_end`에서 차감된다.
- UTC 기준 `train_end < validation_start <= validation_end`를 지키고 각 검증 구간의 ID는 다르게 정한다.
- Search, Confirmation, 봉인 Holdout 순서로 검증 기간을 겹치지 않게 놓는다. 기존 `holdout_start`는 고정한다.
- 고객이 중시하는 계절·운영 조건을 Search와 빠른 검사 구간에 담을 수 있는지 집계와 온톨로지 구조로 확인한다.
- `screen_fold_ids`는 서로 다른 Search 구간을 대표하도록 고른다. 각 분할에 학습·검증 최소 행 수를 확보한다.
- 시간순 분할이 필요 없으면 그룹 혼입 방지에는 `group_kfold`, 분류에는 `stratified_kfold`, 독립 표본에는 `kfold`를 고려한다.
- 비시간 분할은 2개 이상 폴드와 Confirmation 비율 0.1~0.4를 정한다. 빠른 검사에는 `fold-1`부터 실제 폴드 ID를 쓴다.

## 비교와 검증
- 수치 예측에서 고객이 같은 조합의 과거 평균·중앙값과 비교한다면 조합을 구성하는 승인된 열을 모두 `categorical_rule_baselines`에 등록한다. 각 열 및 등록한 모든 열의 조합별 평균·중앙값을 학습 구간에서 계산한다. 처음 보는 조합이나 열 값이 빠진 조합은 학습 구간 전체 값으로 보완한다. 합의한 비교를 임의로 생략하거나 더 약한 규칙으로 바꾸지 않는다.
- `comparison`에 언급된 운영 규칙을 먼저 검토한다. 합의한 날짜 차이만큼 이전 값은 `lag`(일수), 이전 달력 월의 값은 `month_lag`(개월 수, 해당 월에 여러 관측이 있으면 공개된 값의 평균), 과거 N회 평균은 `trailing_mean`, 같은 요일의 과거 N회 평균은 `same_weekday_mean`으로 표현한다.
- 전년 동월처럼 월 단위 비교를 합의했다면 해당 월수를 `month_lag` 하나로 등록한다. 일수나 행 순서로 근사하지 않는다. 비교할 월의 과거 자료가 있는지 확인한다.
- 시간순 회귀의 `temporal_rule_baselines`에는 기록 주기와 가용 시각에 맞는 규칙을 고른다. `rolling_observed`에서는 세 시각(결정·결과 발생·공개)이 현재 예측보다 앞선 과거값만 쓴다.
- `rule_baselines`는 원시 값을 그대로 예측값으로 쓰므로 이진 분류에는 `[0, 1]` 범위의 확률 점수 열만 넣으며, 범주 값은 `categorical_rule_baselines`에 넣고 쓸 점수 열이 없으면 `rule_baselines: []`로 둔다.
- `consultation.decision_terms.critical_slices`의 각 항목을 그대로 `slice_id`로 써서 `slice_specs`를 등록한다. 구간별로 확인한 실제 조건을 사용하고 범주 이름이나 대표값을 임의로 만들지 않는다.
- 결정 전 알 수 있는 값이나 근거가 있는 구조 조건으로 구간을 정한다. 확인되지 않은 범주 표기는 추정하지 않는다.
- `slice_specs`의 `column`은 `metadata.approved_inputs`에서 고른다. 승인된 값과 Search 검증 표본으로 확인할 수 없는 필수 구간은 임의로 대체하지 말고 `rationale`에 이유를 남긴다.
- `slice_specs`는 `slice_id`, `column`, `op`, `value`를 담는다. `in`은 값 목록, `is_missing`은 `null`을 쓴다.
- 목표·입력 권한·봉인 범위·시드·최종 학습 범위는 합의한 그대로 유지한다.
- 검증 오류가 나면 `validation_error`와 `fold_row_counts`를 보고 제안서를 고친다.
- 제안서 한 건을 스키마에 맞춰 반환한다. 확정과 실행은 심판이 맡는다.
