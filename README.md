# BoatRacePredictions

ボートレースの出走表・結果データからランキングモデルと三連単 v1 予測を学習し、当日予測・簡易バックテスト・Web UI を提供します。

## 主な機能

- `rowdata` の取得・更新
- `data/processed` への学習用データ生成
- ranker / classifier / 三連単 v1 calibrator の学習
- 当日レースの順位予測・三連単候補出力
- 荒れ度、穴候補、決着パターンの表示
- 直近期間の簡易バックテスト
- Google Drive zip 連携用スクリプト

v2/v3 追加学習、Phase3 rerank 最適化、full trifecta 評価コマンドは削除済みです。学習と予測は v1 を主系統として実行します。

## セットアップ

```bash
bash sh/env_setup.sh
bash sh/open_conda_shell.sh
```

Windows では以下を使用します。

```bat
bat\env_setup.bat
bat\open_conda_shell.bat
```

## 基本コマンド

```bash
boatrace-backfill-rowdata --rowdata rowdata
boatrace-build --rowdata rowdata --output data/processed
boatrace-train --config configs/train.yaml
boatrace-train --config configs/train.yaml --skip-evaluation
boatrace-train --config configs/train.yaml --skip-variant-evaluation
boatrace-predict-today --config configs/train.yaml --venue 15 --race-no 1
boatrace-predict-today --config configs/train.yaml --venue 15 --race-no 1 --courses 213456
boatrace-predict-today --config configs/train.yaml --venue 15 --race-no 1 --course-overrides 1=2,2=1
boatrace-webui
boatrace-webui-today
```

## 学習パイプライン

当日予測UIでは「スタートの早い・遅いを仮定して予測する」を開き、各艇のSTを
予測に使うST（0～1秒）を直接入力できます。初期値は当日予測と同じ処理で作る通常STです。
例えば通常STが0.16秒なら入力欄にも0.16が入り、0.13へ変更すると0.13秒を使って予測します。
未変更の艇は通常予測の値をそのまま使います。通常STが取得できない艇は空欄になり、直接入力できます。
公式直前情報から展示STが取得できる場合は、各艇の通常STと並べて参考表示します。
F/Lの表示は保持し、未発表・取得失敗は明示します。展示STで予測用STを自動上書きすることはありません。
アクセス拒否などの取得エラーは画面に表示し、「ST参考値を再取得」でキャッシュを更新できます。
参考STの取得結果は最大5分キャッシュし、レース・日付・進入設定ごとに区別します。
入力後に予測ボタンを押すと、STに関連する特徴量を再計算して順位・三連単を出し直し、
通常ST・変更後ST・通常と変更後の予想順位を比較表示します。「すべて通常に戻す」で解除できます。
これは入力を変えた参考予測であり、仮定の実現確率や厳密な条件付き確率ではありません。
モデルの再学習は不要で、過去ST履歴や保存モデルは変更しません。

### Top3的中確率の評価

アンサンブルの `valid_calibrated` / `test_calibrated` は、当日予測と同じ確率補正表を適用した後の
120候補を使って、的中率・回収率・Top3的中確率を評価します。
Top3モデルの入力特徴量は学習・当日予測と共通の処理で生成します。同率候補は買い目の数値順で並べ、
UI・正解ラベル・評価の順位を統一します。`valid_raw` / `test_raw` は未校正の比較用であり、
補正後確率で学習したTop3モデルの確率評価は行いません。
各variant単体は本番アンサンブル用の確率補正表・Top3モデルを流用せず、従来どおり単体比較します。

修正前の結果がある環境では、以下で順位モデル・STモデルなどの完了済み学習を再利用できます。

```bash
boatrace-train --config configs/train.yaml --resume --skip-variant-evaluation
```

同率時の扱いをそろえるため、旧版のTop3的中確率モデルだけは再作成し、古い最終評価も再計算します。
`evaluation_version: 2` / `probability_source: adjusted_probability` が更新済み評価の目印です。
`train_full_resume` はtrainステップの完了markerがあるとtrain自体をスキップするため、
評価更新だけが目的の場合は上記コマンドを直接実行してください。
設定・データが変わっていれば通常のチェックポイント判定に従い再学習されます。

なお、Top3モデルの学習レポートは学習データへの当てはまりです。
処理経路の一致だけで未知期間への性能が保証されるわけではありません。

### ST予測の比較実験

`models.st_prediction.enabled: true` の場合、`boatrace-train`（`train_full` を含む）の最後に、
軽量なST回帰モデルと比較用の順位モデルを学習します。現行アンサンブルのweight・当日予測は変更しません。

- STモデルの入力は選手の過去ST、場、艇番、実進入コースなどのレース前情報のみです。本番STは正解としてのみ使用します。
- 比較実験は時系列分割です。train期間の先頭80%を候補学習期間とし、それ以後の日付のvalidレースだけを評価します。
- 順位学習用の予測STは日付単位の時系列OOFで作成します。最初の期間は履歴学習用とし、比較する両順位モデルから共通で除外します。
- 同一レース群・同一設定のLightGBMで、既存proxyのみ／予測ST特徴7項目追加を比較します。既存proxyは残します。
- 初期値は `max_train_races: 0` / `max_eval_races: 0`（件数上限なし）、OOF 3分割、STモデル80反復、CPU 2スレッドです。
- 比較用順位モデルは `ranker_iterations: 0` により本番の `model.iterations` に追従します。正の値を指定すれば固定できます。
- 「全件」は時系列分割後の対象期間内の全件です。評価期間のレースやOOFの初期学習期間を順位学習へ戻して増やすことはありません。
- 本番規模の検証は `bash sh/train_full.sh`（Windowsは `bat/train_full.bat`）で自動実行します。必要メモリ・時間は小規模検証より増えます。
- ST設定の変更も既存の学習チェックポイント署名に含まれるため、旧設定の結果は再利用されません。設定変更後のresumeでも、既存の仕様上、他の学習ステージから再実行される場合があります。
- 進入コースや着順が不明・重複するレースは除外し、ST正解の欠損・F/Lなども除外します。実使用件数をレポートへ記録します。

結果は `artifacts/metrics.json` の `st_prediction_experiment` と、
`artifacts/st_prediction_experiment.json` に保存します（保存先は既存metricsと同じディレクトリ）。
STのMAE/RMSE、隣艇より先に出るかの正解率、1位艇的中率、三連単Top1/3/5/10/12/20的中率、
log_loss、追加前後の差分、Top3/Top12の改善・悪化レース数を確認できます。
ログの `delta=+...pp` は的中率の差（パーセントポイント）です。

これは**順位モデル単体から未校正の同一方式で三連単へ変換した比較**であり、
classifier・確率補正を含む本番アンサンブルの改善を保証する評価ではありません。
まずこの差分と標準誤差を確認し、有効なら本番への組み込みを検討してください。
STモデル・両順位モデルは `st_prediction_experiment.joblib` に保存します。
`src.models.st_prediction.predict_experiment_scores` から保存した実験モデルを再利用できます。

`--resume` は完了済みの比較実験を再利用します。`--skip-variant-evaluation` でもこの比較は実行し、
`--skip-evaluation` は実験モデルの学習・保存のみ行います。比較自体が不要なら `enabled: false` にしてください。

Linux:

```bash
bash sh/train_full.sh
bash sh/train_full_resume.sh
```

Windows:

```bat
bat\train_full.bat
bat\train_full_resume.bat
```

Skip all post-training metrics and run model training/artifact saving only:

Linux:

```bash
SKIP_TRAIN_EVALUATION=1 bash sh/train_full.sh
SKIP_TRAIN_EVALUATION=1 bash sh/train_full_resume.sh
```

Windows:

```bat
set SKIP_TRAIN_EVALUATION=1
bat\train_full.bat
```

Skip individual model/variant metrics while keeping ensemble metrics:

Linux:

```bash
BOATRACE_TRAIN_SKIP_EVALUATION=1 bash sh/train_full.sh
```

Windows:

```bat
set BOATRACE_TRAIN_SKIP_EVALUATION=1
bat\train_full.bat
```

## Neural / GPU Setup

`env_setup` はニューラル variant 用の依存関係をデフォルトでインストールします。`PYTORCH_DEVICE` のデフォルトは `auto` です。

CPU版PyTorchを使う場合:

```bash
PYTORCH_DEVICE=cpu bash sh/env_setup.sh
```

CUDA版PyTorchを使う場合:

```bash
PYTORCH_DEVICE=gpu PYTORCH_CUDA_VERSION=cu121 bash sh/env_setup.sh
```

デフォルト動作（`nvidia-smi` がある場合だけGPUを使う）:

```bash
PYTORCH_DEVICE=auto bash sh/env_setup.sh
```

Windows:

```bat
set PYTORCH_DEVICE=gpu
set PYTORCH_CUDA_VERSION=cu121
bat\env_setup.bat
```

`train_full` は以下の順で実行します。

1. Google Drive mount
2. zip からローカル更新
3. `boatrace-build`
4. `boatrace-train`
5. zip を Google Drive へ更新

`train_full_resume` は同じステップを marker ファイルでスキップしながら再開します。

## 主要設定

- `configs/train.yaml`: データ期間、学習期間、モデル、アンサンブル、artifact path を定義します。
- `models.lightgbm_variants`: LightGBM variant の有効化と並列数を定義します。
- `models.xgboost_variants`: XGBoost variant の有効化と並列数を定義します。
- `models.ensemble`: v1 ranker ensemble の探索設定を定義します。
- `artifacts.trifecta_calibrator_path`: 三連単 v1 calibrator の保存先です。

## スクリプト

- `sh/train_full.sh`, `bat/train_full.bat`: フル学習
- `sh/train_full_resume.sh`, `bat/train_full_resume.bat`: 再開可能なフル学習
- `sh/zip_update_local.sh`, `bat/zip_update_local.bat`: Drive zip から復元・rowdata 更新
- `sh/zip_upload.sh`, `bat/zip_upload.bat`: rowdata / data / artifacts を zip 化して Drive に更新
- `sh/full_ui.sh`, `bat/full_ui.bat`: 通常 Web UI
- `sh/today_ui.sh`, `bat/today_ui.bat`: 当日予測 UI
- `notebooks/colab_train_full.ipynb`: Google Colab で `train_full` 相当を実行するNotebook

## 注意

- v2/v3 用の古い artifact が `artifacts` に残っていても、通常の学習・予測経路では読み込まれません。
- パッケージを editable install 済みの環境では、コマンド一覧を更新するために `python -m pip install -e .` を再実行してください。

## 当日予測の外部補正（任意）

両方の当日予測UIで「外部予測を利用しますか？」を選択できます。初期値のNoでは
補正用の情報取得・Jev呼び出しを行いません。Yesでは当日の番組表の締切予定時刻（日本時間）まで、
記事を使う場ではBOAT RACE公式のピットレポートと推奨レース展望のうち、対象レースで取得できたものを使います。
丸亀は従来の公式予想紙PDF、それ以外は下記で有効化した場の予想ページ・予想紙を優先し、
欠けている種類の情報だけを全国公式に問い合わせます。
全場で同じ処理を利用できますが、全レースに記事があるわけではありません。
[24場の公式情報の調査結果と利用上の注意](docs/jev_sources.md)も参照してください。

6艇の出走順（艇番）と登録番号を照合します。登録番号がない表は6艇全員の氏名で確認します。
選手コメントから出足・回り足、伸び、起こしの状態を判定します。
欠けた艇のコメントは中立とし、予想印・買い目・結果記事は入力しません。
枠なり以外の進入を指定した場合は、展望を使わず選手コメントだけを利用します。
順位予測モデルと学習処理は変更しません。再学習は不要です。

展望から主導・攻め候補、追走・展開利候補、内側で残る候補を根拠文付きで抽出します。
艇番と根拠文が一致し、解釈の確信度が十分な関係だけを使います。「センターに引くなら」等の
条件付き記述は、条件を確認できないため使いません。主導艇が上位に入り、追走艇がその後ろに
続く候補などを小幅に加点します。展望部分の初期強度は0.08で、コメント補正との合算後も
倍率0.9～1.1の上限を維持します。取得・判断不能時は展望を使わず、その理由を表示します。

Streamlit CloudのSecretsのトップレベル（最初の `[セクション名]` より上）に以下を設定してください（デフォルトは無効）。

```toml
jev_enabled = true
jev_api_key = "YOUR_API_KEY"
jev_model = "jev-1.14.0"
jev_strength = 0.10
jev_local_venues = [] # 空の場合は全国公式と丸亀PDFのみ
```

丸亀以外の場別サイトは初期状態では無効です。自動取得と外部AI送信の利用条件を確認し、
必要な許諾を得た場だけ指定してください。例：常滑・唐津なら `jev_local_venues = ["08", "23"]`。
環境変数なら `JEV_LOCAL_VENUES=08,23`。一括指定 `"all"` は丸亀・芦屋を除く22場です。
芦屋の場別記事は利用条件確認後に個別指定します（例：`jev_local_venues = ["all", "21"]`）。
徳山（18）と大村（24）を含めた場合、この2場は日刊スポーツの情報やJevを使わず、
徳山は展示の一周・まわり足、大村はモーターの直近成績で三連単を補正します。
この2場の数値補正のみなら `jev_enabled = true` と `jev_local_venues = ["18", "24"]` でAPIキー不要です。
6艇を照合できない場合やデータ不足時は通常予測に戻します。
場別サイトの設定を省略しても、全国公式と従来の丸亀PDFは利用できます。

Secretsがなければ同名の大文字環境変数 `JEV_ENABLED` / `JEV_API_KEY` /
`JEV_MODEL` / `JEV_STRENGTH` を参照します。キーはGitへ登録しないでください。
既存環境は `python -m pip install -e .` でPDF抽出用の依存関係を更新します。
CloudではコードとSecretsの更新後にRebootし、画面末尾の「追加の場別サイト」の件数を確認します。
`"all"` の場合は22場です。0場なら設定が読み込まれていないか、空または無効な指定です。
「外部予測」をYesにすると、選択した場の取得設定も確認できます。
Cloudで使用される `app/requirements.txt` は、ルートの `requirements.txt` を参照します。
依存パッケージを追加する際はルート側を更新してください。

- 補正倍率は0.9～1.1に制限し、最後に120通りの合計が1になるよう再正規化します。最終確率の変化幅は再正規化にも依存します。
- Jevの確信度はコメント解釈の確かさであり、勝率ではありません。不明・低確信の判定は中立とします。
- 画面右下に有効・無効、補正成功・見送り理由を表示します。「Jev補正の詳細」の「参照した～」は判定に使った情報源、「～の掲載状況を確認」は確認したものの使わなかった情報源です。コメント件数、6艇の判定、展開の役割、補正前後の上位20候補も確認できます。全国公式と新しい場別サイトの文章は転載せず参照先を表示します。
- Top3的中確率は補正前の参考値として表示し、補正後は未検証のため自動購入判定を停止します。オッズがあれば期待値自体は補正後確率で計算します。
- キーなし、締切不明・経過、利用できる情報なし、APIエラー時は通常v1へ戻ります。TLS検証を無効化したり、取得制限を回避したりはしません。
- 全国公式HTMLは分単位でメモリ内、PDFは1時間キャッシュし、同一レース・出走者・入力内容・モデル・指示の判定を再利用します。APIはローカルキャッシュ単位でUTC日付あたり50回、同一プロセスで3秒以上の間隔に制限します。複数サーバー共通の利用上限ではなく、Cloud再起動で消える場合があります。
- `artifacts/jev_cache` にPDF・判定履歴を保存します。APIキーは保存しません。自動取得・外部APIへの送信・保存に関する各情報源の利用条件とAPI料金を確認した上で有効化してください。

実際のPDF書式変更やアクセス制限により利用できない場合があります。補正の精度向上・回収率改善は保証しません。
API形式は [TypeSafe公式ドキュメント](https://docs.typesafe.ai/api/system-one) を参照しています。
