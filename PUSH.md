# 推到 GitHub

## 1. 建空仓库

在 GitHub 新建仓库页面，**三个开关全部关掉**：

| 选项 | 设为 |
|---|---|
| Add README | **Off** |
| Add .gitignore | **No .gitignore** |
| Add license | **No license** |

本仓库已自带这三个文件。GitHub 那边再建一份会导致 push 撞车
（`rejected: fetch first`），得先 pull 再 merge，白折腾。

Visibility 选 Public 或 Private 都可以，见文末。

## 2. 推

```bash
cd durian-quant
git init
git add .
git commit -m "Measurement artifacts and analysis for the ICPADS 2026 paper"
git branch -M main
git remote add origin https://github.com/xiaolin200206/Durian_quant.git
git push -u origin main
```

## 3. 推之前自查

```bash
python3 analysis/verify_claims.py                          # 79 passed, 0 failed
git status --porcelain | grep -E "\.(pt|onnx|tflite)$"     # 应无输出
```

## 4. 推之后

**a. 确认 CI 跑起来了。** Settings → Actions，push 后 `verify-claims` 会自动执行。
README 顶部可以加徽章：

```markdown
![verify](https://github.com/xiaolin200206/Durian_quant/actions/workflows/verify.yml/badge.svg)
```

**b. 把链接写进论文。** ICPADS 单盲，可以放真实链接。加在 Data Availability
那节末尾：

```latex
Code and measurement data: \url{https://github.com/xiaolin200206/Durian_quant}
```

加完 `pdflatex icpads.tex` 跑两遍，7 页还有余量。

**c. 中稿后（9/1）打 tag：**

```bash
git tag -a icpads2026 -m "Camera-ready version"
git push --tags
```

再去 Zenodo 关联仓库拿 DOI，长期引用更稳。

## License 说明

- **代码 AGPL-3.0** —— 别人拿去改、或拿去做网络服务，必须开源他们的全部代码。
  对商业竞争者是实质威慑。也是 Ultralytics 自己的许可证，`dwstack.py` 依赖它。
- **测量数据 CC BY 4.0** —— 随便用，引用论文即可。
- **数据集和权重不在仓库里**，不适用任何许可证。

每个 `.py` 文件头部都盖了 AGPL 声明，单个文件被复制走时也带着许可证。

## 关于时间戳

防洗稿真正靠的是先手证据，不是许可证：EasyChair 有投稿记录，GitHub 有 commit
时间，两边都是今天。加上数据集不公开，别人拿走代码也复现不出你的数字。

## 想更保守

先建 **Private**，9/1 ICPADS 出结果后再转 Public。代价是投稿时论文里放不了链接
（可以改成"will be released upon acceptance"）。
