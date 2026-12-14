# 共有アンカー視点によるガウシアン・スプラッティング配信の多人数視聴：実際の頭の動きで何が変わるか

[English](README.md) | 日本語

山崎 幸之助。4 ページの研究の論文（IEEE 会議形式、英語版と日本語版）、コード、結果です。

動的 3D ガウシアン・スプラッティングの遠隔描画サーバは、通常、視聴者ごとに 1 視点を描画します。往復遅延の分だけ遅れて届いた映像を、端末はどのみち今の頭の姿勢へずらし直すので、サーバは代わりに K 本の共有**アンカー視点**（色＋深度）を描画できます。アンカーは視聴者が報告した位置に k-means を当てて置き、各端末は最寄りのアンカーをずらします。場面の中心を見る模擬視聴者では、描画を 1/32 にしても損失は 1 dB に満たない程度です。実際の 6 自由度の頭の動き（EyeNavGS の記録）では、視聴者が*どこを見るか*が決め手になります。場面の中心を向く通常（ピンホール）のアンカーは 10 dB 以上劣り、広角（魚眼）のアンカーが必要になりますが、そのぶんビットレートが上がります。

論文：[English](paper2/main_en.pdf) · [日本語](paper2/main_ja.pdf)

## 構成

```
paper2/          main_en.tex / main_ja.tex と PDF、bib.tex、make_tables.py、gen/（表と本文中の数値、自動生成）
anchors/         実験コードと実行スクリプト
  anchor_eval.py   中核：視聴者群、アンカーの配置、描画（gsplat）、端末でのずらしと混合
  codec2.py        表 I     模擬視聴者、符号化あり（x265）              run_codec2.sh
  scale.py         表 II    視聴者数                                    run_scale.sh
  ren.py           表 III   配置（Ren 型の比較手法を含む）              run_ren.sh
  traces.py        EyeNavGS の頭の動きの読み込みと統計
  real.py          表 IV、V と N = 1056 / 姿勢クラスタリングの結果      run_real.sh（run_realfish.sh、run_real2-4.sh から呼ばれる）
  rate_fish.py     1 秒区間の配信レート                                 run_real4.sh
  rotcheck.py      回転だけのときのずらし                               run_rotcheck.sh
  anchor_codec.py  深度のばらつき（sigma）の地図（副次的な結果）
  bench_sender.py  送信側の描画・符号化のコスト
  out/             make_tables.py が読む結果ファイル（json、log、jsonl）
realvideo/mvdata.py  Neural 3D Video の読み込み
```

## 再現

**表と数値**（GPU もデータも不要。Python 3 と NumPy）。リポジトリのルートで次を実行します。

```
python -I paper2/make_tables.py
```

`anchors/out/` から `paper2/gen/*` を書き直します。出力はコミット済みのファイルと同一です。

**論文**：`paper2/` で `tectonic -X compile main_en.tex` と `tectonic -X compile main_ja.tex` を実行します（XeLaTeX であれば何でも構いません。日本語の論文は Windows のフォント Yu Mincho / Yu Gothic を使います）。

**実験**（GPU。Python 3.10、CUDA 12.1、torch 2.4、gsplat 1.5、libx265 つきの ffmpeg を PATH に置くか `$FFMPEG` で指定）。スクリプトは `anchors/` から、`ROOT` をこのリポジトリに設定して実行します。実際の頭の動きを使う実行には `TRACES`（EyeNavGS のフォルダ）が必要です。`DATA` の既定値は `realvideo/data`、`RUNS`（学習済みのガウシアンのストリーム）の既定値は `runs/`、`PY` の既定値は `python` です。どのスクリプトも `anchors/out/` に書き出します。

| 結果 | コマンド |
|---|---|
| 表 I（模擬視聴者、符号化あり） | `DEPTHBITS=8 NVIEW=1 KS=8,16,32 SUF=_final bash run_codec2.sh` |
| 表 II（視聴者数） | `bash run_scale.sh` |
| 表 III（配置） | `bash run_ren.sh` |
| 表 IV（実際の頭の動き、符号化なし）と本文中の姿勢クラスタリングで向けたアンカー | `bash run_realfish.sh` |
| 表 V（実際の頭の動き、符号化あり） | `bash run_real3.sh`、`bash run_real4.sh`（1 秒区間のレート `rate_{pin,fish}_h_*` も） |
| N = 1056、半分の解像度の深度、1.4 倍の魚眼 | `bash run_real2.sh` |
| 回転だけのときのずらし | `bash run_rotcheck.sh` |
| 頭の動きの統計 | `python -I traces.py $TRACES > out/traces_stats.log` |
| sigma の地図（cook_spinach） | `cd realvideo; MVDS=n3dv/cook_spinach OUT=../anchors/out python -I ../anchors/anchor_codec.py stream_n3dv_cook_spinach_s4_dens` |
| 送信側のコスト | `cd realvideo; MVDS=n3dv/<scene> OUT=../anchors/out python -I ../anchors/bench_sender.py stream_n3dv_<scene>_s4_dens > ../anchors/out/bench_sender.log` |

iPhone のフレーム時間（`anchors/out/live_reports.jsonl`：ページ、設定、フレーム時間の統計、ブラウザのユーザーエージェント。個人データは含みません）は、このリポジトリに含まれない Web ページで測定しました。`make_tables.py` はそれを要約するだけです。

信頼区間：同じ視聴者がフレーム、時刻、場面をまたいで繰り返し現れるため、± の値は視聴者単位のブートストラップ（10 000 回の再標本化、`make_tables.py` の `cci`）による 95 % 区間です。単位は、表 III では評価対象の 16 人、実際の頭の動きの結果では EyeNavGS の記録（`real.py` の出力の `ids`）です。符号化ありの着席の実行（表 V）は `ids` を出力するようになる前のものです。符号化なしの着席の実行と同じコード、シード、席を使っているので、その `ids` を使います（`make_tables.py` は、評価した視聴者の数がどの時刻でも一致することを確かめます）。

## データ（同梱していません）

- **Neural 3D Video**（Li ら、CVPR 2022、CC BY-NC 4.0）：<https://github.com/facebookresearch/Neural_3D_Video/releases> の場面の zip を `realvideo/data/n3dv/<scene>.zip` として置きます（初回の使用時に展開されます）。
  場面：cook_spinach、flame_steak、cut_roasted_beef、sear_steak、coffee_martini。解像度は 1/4（676x507）です。
- **EyeNavGS** の Rutgers 分（Ding ら、ACM MM 2025、Apache-2.0）：
  <https://github.com/symmru/EyeNavGS_Rutgers_Dataset>。`TRACES` をそのルート（`scene_setting.csv` と `dataset/` があるフォルダ）に設定します。
- **ガウシアンのストリーム**：場面ごとに動的 3DGS のストリーム 1 本、`runs/stream_n3dv_<scene>_s4_dens.pt`（テンソル `means`、`quats` はフレームごと、`scales`、`opac` は共通、`rgb` は静的またはフレームごと）。
  これは著者の関連研究 *Receiver-Side Frame-Rate Up-Conversion with a Risk Gate for Tracked Gaussian Splatting Streams* の追跡型ガウシアンのストリーム（Dynamic 3D Gaussians を gsplat 上で再実装したもの）で、
  その `train_stream.py 7000 150 dens` で学習しました（フレーム 0 は密度化ありで 7000 反復、以降はフレームごとに 150 反復）。
  ストリームは配布していません（CC BY-NC のデータから派生しており、サイズも大きいため）。

## ライセンス

| 項目 | 用途 | ライセンス | このリポジトリへの収録 |
|---|---|---|---|
| コード、`anchors/out/` の結果 | 本研究 | MIT（`LICENSE`） | あり |
| 論文（`paper2/` の LaTeX ソース、図、PDF） | 本研究 | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | あり |
| Neural 3D Video（Li ら、CVPR 2022） | 評価用の 5 場面 | CC BY-NC 4.0（非商用） | なし（それで測った PSNR とレートのみ） |
| EyeNavGS の Rutgers 分（Ding ら、ACM MM 2025） | 頭の動きの記録 | Apache-2.0 | なし（統計と結果のみ） |
| gsplat | ラスタライザ | Apache-2.0 | なし（依存関係。呼び出すだけで複製はしていません） |
| PyTorch、NumPy | 計算 | BSD-3-Clause | なし（依存関係） |
| FFmpeg、x265 | 映像の符号化（外部ツール） | LGPL/GPL | なし |
| IEEEtran | 論文のクラス | LPPL | なし |
