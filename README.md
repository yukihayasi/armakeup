# ARmake — ARメイク＋顔型・パーソナルカラー診断連携

MediaPipe Face Mesh / Hands と OpenCV を使ったリアルタイムARメイクの試作プログラムです。リップ・チーク・アイシャドウを指で描画し、色や質感を変更できます。顔特徴量のリアルタイム表示と、既存の顔型診断／パーソナルカラー診断の結果表示に対応しています。

## ファイル構成

| ファイル | 役割 |
| --- | --- |
| `main.py` | ARメイクの起動・カメラ・操作・診断呼び出し |
| `masks.py` | メイクの描画領域マスク |
| `ui_utils.py` | 操作パネル |
| `face_analysis.py` | 顔形状比率の計算・表示 |
| `diagnosis_bridge.py` | 顔型／パーソナルカラー診断の既存コードを呼び出す |
| `diagnosis_config.example.json` | ローカルパス設定のひな形 |
| `requirements.txt` | ARmake側の主要ライブラリ |
| `.gitignore` | ローカル設定・結果・仮想環境をGit管理から除外 |

## 外部診断プログラムについて（重要）

**このリポジトリだけでは顔型・パーソナルカラー診断は動きません。** 診断のアルゴリズムは以下の別プロジェクトに依存します。各自のPCにそれぞれのプロジェクトをダウンロードし、必要なモデル／ライブラリも各プロジェクトの説明に従って用意してください。第三者のソースコードは、このリポジトリに再配布していません。

- 顔型診断: [face_shape_recognizer](https://github.com/anjaliskaria/face_shape_recognizer)（`get_measurements()`・`classify()` を呼び出す）
- パーソナルカラー診断: [Seasonal-Color-Analysis](https://github.com/tkamali2020/Seasonal-Color-Analysis)（`src/main.py` の `process_image()` を呼び出す）

※顔型は輪郭の6分類であり、日本の顔タイプ診断8分類とは異なります。診断は推定であり、正確性が保証されたものではありません。

## Windowsでの起動例

Python 3.10または3.12環境で、VS Codeのターミナル（PowerShell）から：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item diagnosis_config.example.json diagnosis_config.json
```

`diagnosis_config.json` を開いて、外部診断コードの実際の保存先を記入します（次のパスは例です）。

```json
{
  "face_shape_script": "C:/Users/USER/Documents/face_shape_recognizer/face_shape_recognizer.py",
  "personal_color_root": "C:/Users/USER/Documents/Seasonal-Color-Analysis"
}
```

そのうえで：

```powershell
.\.venv\Scripts\python.exe main.py
```

- `P`：現在の顔画像を使い、顔型・パーソナルカラーを1回診断
- `N`：診断パネルの表示／非表示
- `V`：顔特徴量パネルの表示／非表示
- `1 / 2 / 3`：チーク／リップ／アイシャドウ切り替え

診断結果はローカルの `diagnosis_output/latest_result.json` に保存されます。このフォルダは `.gitignore` で公開対象から除外しています。入力の顔画像は診断ブリッジ内では一時ファイルとして使い、処理後に削除します。

## 開発上の注意

- 今回の段階では **自動メイク推薦は未実装**です。診断結果をARmakeに渡して表示するところまで対応しています。
- 実行している `main.py` はMediaPipeの旧 `mp.solutions` APIを使っているため、互換性が確認しやすい `mediapipe==0.10.21` を指定しています。最新版では旧APIを利用できない場合があります。
- 上の `requirements.txt` はARmake側の主要依存です。外部診断プログラムには別の依存ライブラリが必要な場合があります。
- 診断設定の実ファイルと診断結果はGitHubにコミットしないでください。顔画像や被験者情報も公開しないでください。
- 既存のGitHubの `main.py` に改良を加えている場合は、上書きする前に差分を確認してください。

## 動作確認について

Python構文チェックおよびファイル構成の確認を行っています。外部診断プログラムとWebカメラを使用する実機確認は各自の環境で行ってください。
