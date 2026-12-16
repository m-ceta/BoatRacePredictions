# Jev補正の公式情報源（2026-12-16 調査）

## 今回の取得範囲

全24場で、選択した日・場・レースの [ピットレポート](https://www.boatrace.jp/owpc/pc/race/pitreport?hd=20261016&jcd=04&rno=7) と
[レース一覧の推奨レース展望](https://www.boatrace.jp/owpc/pc/race/raceindex?hd=20261110&jcd=14) が対象。
掲載は開催・レースごとに異なる。[12R限定の例](https://www.boatrace.jp/owpc/pc/race/pitreport?hd=20260908&jcd=09&rno=11)もある。
「熱戦レース」は事後記事なので対象外。推奨レース番号が違う展望は流用しない。
公式の選手リンク順と登録番号で艇番を照合し、同姓など一意に対応できない姓には艇番を付けない。
丸亀は従来の前日予想紙を優先する。ほかの場は下記の設定で場別ソースを追加できる。

## 場別取得（第4・第5段階）

Streamlit Secrets の `jev_local_venues`（例：`["08", "23"]`）か環境変数
`JEV_LOCAL_VENUES`（例：`08,23`）に、利用許諾を確認した場番号を指定する。未指定なら従来通り。
`"all"` は21場で、従来の丸亀、個別許諾が必要な徳山・大村を含まない。
設定しても当日締切前に「外部予測」をYesにして予測した場だけが対象。全場巡回は行わない。

| 場 | 確認するもの |
|---|---|
| 23 唐津 | [出走表](https://www.boatrace-karatsu.jp/mobile/yosou/i_getsyussou.php?day=20260624&race=01)の選手別コメントと予想コメント、不足時は予想紙 |
| 08 常滑・05 多摩川・09 津・10 三国・13 尼崎・14 鳴門・19 下関・20 若松 | 日付指定の予想紙。三国は行単位の文字抽出にも対応 |
| 24 大村 | [レース別出走表](https://omurakyotei.jp/yosou/syussou.php?day=20261216&race=01)と[選手コメント](https://omurakyotei.jp/yosou/comment.php)。過去コメントは使わない |
| 06 浜名湖・22 福岡 | 場別出走表の選手コメント等、不足時は予想紙 |
| 12 住之江 | [前日予想メール](https://www.boatrace-suminoe.jp/txt/yoso_mail.html)の対象Rの前日予想のみ。全体展望や得点率ランキングは対象外 |
| 21 芦屋 | [予想ページ](https://www.boatrace-ashiya.com/sp/index.php?page=yosou-yosou&race=2)のモーター・選手コメント、前日記者予想 |
| 01 桐生・03 江戸川・18 徳山 | 日付照合が必要な固定URLの予想紙。江戸川は対象の2レース組 |
| 02 戸田・04 平和島・07 蒲郡・11 びわこ・16 児島・17 宮島 | 場ごとの日付指定の予想紙 |
| 15 丸亀 | 既存の専用PDF処理 |

URLと抽出処理は [src/jev_venues.py](../src/jev_venues.py) を参照。場別のHTMLは3分単位、
PDFの抽出データは30分単位でプロセス内キャッシュを利用する。6艇分の登録番号を艇番順に確認し、
登録番号欄のない表は全員のフルネームと艇番を照合する。判別不能・紙面変更・通信障害などでは
全国公式で未取得の種類を補う。いずれも確認できなければJevを呼び出さない。
氏名が本文で一意に艇番に変換できない場合や、コメントが記載されていない場合は補正に使えないことがある。
取得先の登録は全場の実サイトで抽出成功を確認したことを意味しない。

## 場別サイトの候補

各場の公開例・案内を調査したもの。記載のある欄でも空欄や開催限定の場合がある。
「未確認」は掲載なしを意味しない。HTML/PDFは公開形式で、機械抽出の成功を示すものではない。

| 場 | 公式の候補ページ・形式 | 選手コメント | レース短評・展望 |
|---|---|---|---|
| 01 桐生 | [前日予想 PDF](https://kiryu-kyotei.com/modules/pdf/?page=index_syussoupdf) | 未確認 | 予想紙あり・本文未確認 |
| 02 戸田 | [予想紙 PDF](https://www.boatrace-toda.jp/pdf/20250627_kenkyu.pdf?ver=1) | 掲載例 | 展開記事 |
| 03 江戸川 | [予想紙 PDF](https://boatrace-edogawa.com/uploads/yosoushi_pdf/01-02.pdf) | 掲載例 | 展開図・予想欄 |
| 04 平和島 | [更新案内 HTML](https://www.heiwajima.gr.jp/help/help.htm) | 場独自の本文未確認 | 前日記者予想の案内 |
| 05 多摩川 | [予想紙 PDF](https://www.boatrace-tamagawa.com/uploads/cdn/banner/pr_banner/pc/data/20260113_kenkyu.pdf) | 掲載例 | 展開予想 |
| 06 浜名湖 | [レース情報 HTML](https://www.boatrace-hamanako.jp/sp/index.php) | コメント欄 | レース別本文未確認 |
| 07 蒲郡 | [予想情報 HTML](https://www1.gamagori-kyotei.com/sp/02service/02service.htm) | 案内あり | 展望・展示気配の案内 |
| 08 常滑 | [前日予想 PDF](https://www.boatrace-tokoname.jp/uploads/cdn/pdf/z_yosou/20260604.pdf?p=20260603204002) | コメント欄 | 記者予想欄 |
| 09 津 | [更新案内 HTML](https://www.boatrace-tsu.com/modules/other/?page=index_faq) | 選手評価と本人談は別 | 記者メモ・直前予想 |
| 10 三国 | [前日予想 PDF](https://www.boatrace-mikuni.jp/uploads/cdn/pdf/z_yosou/20260131.pdf?p=20260130213202) | コメント欄 | 本文未確認 |
| 11 びわこ | [前日予想 PDF](https://www.boatrace-biwako.jp/modules/raceinfo/?page=index_pdf) | 未確認 | 予想紙あり・本文未確認 |
| 12 住之江 | [公式 HTML](https://www.boatrace-suminoe.jp/) | 新聞社サイト案内 | レース展望の案内 |
| 13 尼崎 | [レース情報 HTML](https://www.boatrace-amagasaki.jp/sp/) | コメント欄 | レース別本文未確認 |
| 14 鳴門 | [前日予想 PDF](https://www.n14.jp/uploads/cdn/pdf/z_yosou/20260124.pdf?d=20260123210003) | コメント欄 | 短評例 |
| 15 丸亀 | [前日予想紙 PDF](https://www.marugameboat.jp/asp/marugame/pdf_marugame/pdf/20251205.pdf) | 掲載例 | 展望欄 |
| 16 児島 | [出走表 HTML](https://www.kojimaboat.jp/asp/kyogi/16/sp/syusso0108.htm) | コメント欄 | 展開予想欄 |
| 17 宮島 | [予想紙 PDF](https://www.boatrace-miyajima.com/yosousi/publication.php?date=20260412&mode=1&save=1) | 掲載例 | 展開予想 |
| 18 徳山 | [予想紙 PDF 案内](https://boatrace-tokuyama.jp/modules/raceinfo/?page=index_pdf) | 案内あり | 短評・1マーク図 |
| 19 下関 | [前日予想 PDF](https://www.boatrace-shimonoseki.jp/uploads/cdn/pdf/z_yosou/20260603.pdf) | 掲載例 | 専属予想コメント |
| 20 若松 | [出走表 HTML](https://www.wmb.jp/sp/?race=1) | 掲載例 | レース別本文未確認 |
| 21 芦屋 | [予想 HTML](https://www.boatrace-ashiya.com/sp/index.php?page=yosou-yosou) | モーター履歴と当日談の区別が必要 | 予想ページあり |
| 22 福岡 | [出走表 HTML](https://www.boatrace-fukuoka.com/sp/?page=yosou-syussou&race=12&run=0) | コメント欄 | レース別本文未確認 |
| 23 唐津 | [出走表 HTML](https://www.boatrace-karatsu.jp/mobile/yosou/i_getsyussou.php?day=20260811&race=11) | 時刻付きの追記例 | 前日短評・直前予想欄 |
| 24 大村 | [詳細版 PDF](https://omurakyotei.jp/pdf/yosou/2025/12/20251218_102602.pdf) | 掲載例 | 進入・展開 |

## 利用条件

[全国公式のサイトポリシー](https://www.boatrace.jp/owpc/pc/extra/policy.html) は権利侵害や運営に支障を与える大量アクセス等を禁止している。
自動取得・Jevへの送信・保存・一般公開に対する一括の許諾は確認できていない。
全場一括巡回は行わず、利用者が選んだレースに限る。利用範囲は運用者が事前に確認し、必要な許諾を得るまで無効のままにする。

場別サイトも同様に、[戸田](https://www.boatrace-toda.jp/agreement.html)・[浜名湖](https://www.boatrace-hamanako.jp/sp/index.php?page=other-website)・[宮島](https://www.boatrace-miyajima.com/req.html)にはコンテンツの利用・著作権に関する規定がある。
その他の場も外部AI送信の可否は未確認。新聞社提供記事の権利は場公式の利用条件だけで判断しない。
[ボートレース日和](https://kyoteibiyori.com/terms.html) は対象外。
[徳山の予想紙](https://boatrace-tokuyama.jp/modules/raceinfo/?page=index_pdf)・[大村の予想サイト](https://omurakyotei.jp/yosou/)は
[日刊スポーツの利用条件](https://www.nikkansports.com/policy/copyright.html)を確認し、必要な許諾を得るまで個別指定しない。
