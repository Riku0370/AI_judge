# AI Judge

実写とAI生成画像を分類し、判定に強く影響した領域を元画像に重ねて確認できるWebアプリです。PyTorchで学習したResNet50をFastAPIから呼び出し、画像と判定履歴をローカルで管理します。

[起動方法](#起動方法) · [推論とGrad-CAM](backend/model_service.py) · [学習コード](model/baseline/ResNet50.py) · [20エポック分の記録](docs/training-history.csv)

## 判定例

| 入力したAI生成画像 | 同梱モデルのGrad-CAM |
| :---: | :---: |
| ![海辺の石垣で日向ぼっこする茶トラ猫](docs/coast-cat.jpg) | ![判定時の反応を重ねた画像。右中央付近で反応が強い](docs/coast-cat-gradcam.jpg) |

**この画像はAIで生成しましたが、モデルは「実写」と判定しました。** 画面に表示される信頼度は99.93%でした。この値は2クラスに対するモデルの出力をsoftmaxで変換したスコアで、実際に正解する確率を保証するものではありません。

Grad-CAMでは右中央付近に反応が見られます。ヒートマップから分かるのは予測に影響した領域までで、誤判定の原因や画像の出所は特定できません。[検証用の画像](docs/coast-cat.jpg)を使って同じ操作を試せます。

<details>
<summary>この判定例の条件と再現方法</summary>

OpenAIの画像生成ツールで作成した画像をJPEGに変換し、同梱のモデルに入力しました。生成時のプロンプトは以下のとおりです。

> 検証用のAI生成画像として、沖縄の海辺の低い石垣で日向ぼっこをする一匹の茶トラ猫を、自然な昼の光で撮影したようなリアルな横長写真。奥には鮮やかな青緑の海。猫の全身とひげの質感がわかる構図。人物・文字・ロゴ・透かしは入れない。

同じ画像を取得するには、リポジトリに含まれる `docs/coast-cat.jpg` を使用してください。アプリ起動後、リポジトリのルートから別のターミナルで次のコマンドを実行すると、画像を送信して予測とキャッシュの使用有無を確認できます。

```bash
curl -fsS -F 'image=@docs/coast-cat.jpg' http://127.0.0.1:8000/api/predictions \
  | python3 -c 'import json, sys; d = json.load(sys.stdin); print(d["class_name"], round(d["confidence"] * 100, 2), d["from_cache"])'
```

CPUで初めてこのファイルを送信したときの出力は `real 99.93 False` でした。数値は実行環境によってわずかに変わる場合があります。ここに掲載したヒートマップはAPIから返された画像をJPEGに変換したものです。

</details>

## 起動方法

Python 3.13で動作を確認しました。学習済みの[重み](output/resnet50_real_fake.pth)（約90 MiB）を同梱しているため、アプリを試す際に再学習は不要です。以下はmacOS / Linux向けです。

```bash
git clone https://github.com/Riku0370/AI_judge.git
cd AI_judge
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app:app
```

1. [判定画面](http://127.0.0.1:8000/)を開き、画像を選んで「判定する」を押します。
2. 判定クラス、信頼度、説明文を読み、元画像とヒートマップを比較します。
3. [履歴画面](http://127.0.0.1:8000/history)でファイル名を検索するか、実写・AI生成の分類で絞り込みます。カードを選ぶと過去の結果を再表示できます。

元画像とヒートマップは `data/uploads/` と `data/heatmaps/` に、判定結果と画像のパスは `data/ai_judge.sqlite3` に保存されます。これらはGitの管理対象外です。

> **同名ファイルに注意**　現在はファイル名をキーに結果を再利用します。別の画像を同じ名前で送ると過去の結果が返るため、比較時には異なるファイル名を使用してください。

## 学習と評価

ImageNetで事前学習されたResNet50の最終層を2クラス用に置き換え、Adamで全結合層を学習しました。画像は224 × 224に変換し、ImageNetの平均と標準偏差で正規化します。[データの読み込みと前処理](model/baseline/dataset.py)では学習時のみランダムな左右反転を加えています。

| エポック | 学習正解率 | 検証正解率 | 検証損失 |
| ---: | ---: | ---: | ---: |
| 1 | 77.36% | 81.53% | 0.4320 |
| **18（採用）** | **91.10%** | **88.37%** | **0.2878** |
| 20（最終） | 90.90% | 87.37% | 0.2928 |

検証正解率が最大だった18エポック目のモデルをアプリに採用しています。上の数値は[学習ログ](docs/training-history.csv)から集計しました。独立したテストデータでの最終評価は未実施です。次の検証では、生成モデルや圧縮条件ごとに誤分類を集計し、どの条件で実写と判定しやすいかを調べたいと考えています。

## 実装を読む

| 処理 | コードと設計 |
| --- | --- |
| 画像の受付 | [app.py](app.py) の `POST /api/predictions` がEXIFの向きを反映し、RGB画像を推論処理に渡します。 |
| 推論と可視化 | [model_service.py](backend/model_service.py) がResNet50の `layer4` 最終ブロックから特徴量と勾配を取得し、予測クラスのヒートマップを生成します。AppleのMPSが使える環境ではMPS、それ以外ではCPUを使います。 |
| 説明文 | [explanation_service.py](backend/explanation_service.py) がマップを縦横3区画ずつに分け、平均反応が最大の領域を文章で示します。 |
| 保存・検索 | [storage.py](backend/storage.py) と [database.py](backend/database.py) で画像のファイル保存とSQLiteの検索処理を分離しています。 |
| 画面 | [判定画面](frontend/static/javascript/script.js) と [履歴画面](frontend/static/javascript/history.js) をHTML・CSS・JavaScriptで構成しています。 |

<details>
<summary>学習を試す場合</summary>

学習画像は同梱していません。手元のデータを `archive/rvf10k/{train,valid}/{real,fake}/` に分けて配置し、ルートで `python model/baseline/ResNet50.py` を実行します。初回は事前学習済みの重みを取得するためネットワーク接続が必要です。

現在のスクリプトは `output/test.csv` と `output/test.pth` に出力します。同名ファイルは上書きされるため、既存の結果が必要な場合は退避してください。アプリは引き続き `output/resnet50_real_fake.pth` を読み込みます。

</details>
