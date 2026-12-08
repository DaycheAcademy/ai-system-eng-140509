# تمرین Git و ترمینال

آزمایش در یک دایرکتوری جداگانه زیر `tutorials/runs` انجام می‌شود. اگر قبلاً این نام را استفاده کرده‌اید، نام تازه انتخاب کنید.

```powershell
python -c "import sys; print(sys.executable)"
Get-Location
Get-ChildItem
New-Item -ItemType Directory -Force runs/git-week01
Set-Location runs/git-week01
git init -b main
Set-Content decision.md "Baseline: no alert"
git add decision.md
git -c user.name="Dayche Lab" -c user.email=dayche-lab@example.invalid commit -m "Describe baseline"
git switch -c feature/decision
Set-Content decision.md "Baseline: supervised logistic regression"
git add decision.md
git -c user.name="Dayche Lab" -c user.email=dayche-lab@example.invalid commit -m "Propose logistic baseline"
git switch main
Set-Content decision.md "Baseline: operational no-alert policy"
git add decision.md
git -c user.name="Dayche Lab" -c user.email=dayche-lab@example.invalid commit -m "Record operations baseline"
git merge feature/decision
git status
```

با رفع تعارض در همان فایل هر دو baseline را توضیح دهید. سپس `git add decision.md` و `git commit` را با همان هویت تمرینی اجرا کنید. در کار دونفره، نفر دوم از روی `git log --oneline --graph --all` توضیح دهد هر خط از کدام شاخه آمده است. در Linux برای بررسی محیط `pwd`، `ls -la` و `ps -ef` را معرفی کنید. در Windows معادل بخشی از آن‌ها `Get-Location`، `Get-ChildItem -Force` و `Get-Process` است.
