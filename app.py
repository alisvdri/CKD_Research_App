<div class="result-label">خروجی دسته‌بندی</div>
                  <div class="result-value {tone}">{persian_label}</div>
                  <div class="result-label">امتیاز احتمالاتی مدل برای کلاس CKD</div>
                  <div class="result-value">{ckd_prob * 100:.1f}%</div>
                  <div class="metric-note">برچسب فنی: {label}</div>
                </div>
                """, unsafe_allow_html=True)
                st.progress(min(max(ckd_prob, 0.0), 1.0))

        lr_pred = int(models["Logistic Regression"].predict(sample)[0])
        svm_pred = int(models["SVM (Linear)"].predict(sample)[0])
        if lr_pred == svm_pred:
            if lr_pred == 1:
                st.warning("هر دو مدل نمونه را در گروه CKD دسته‌بندی کرده‌اند.")
            else:
                st.success("هر دو مدل نمونه را در گروه Not CKD دسته‌بندی کرده‌اند.")
        else:
            st.warning("نتیجه دو مدل یکسان نیست؛ بررسی تخصصی داده‌ها ضروری است.")

        st.caption(
            "درصد نمایش‌داده‌شده، امتیاز احتمالاتی خروجی مدل است و به‌معنای "
            "احتمال پزشکی کالیبره‌شده یا ریسک قطعی بیمار نیست."
        )

    st.markdown('<div class="section-title">عملکرد مدل‌ها در ارزیابی</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">نتایج اعتبارسنجی متقاطع طبقه‌بندی‌شده ۵ بخشی '
        'روی دیتاست پروژه، با پیش‌پردازش داخل Pipeline.</div>',
        unsafe_allow_html=True
    )
    metric_cols = st.columns(2)
    for col, name in zip(metric_cols, ["Logistic Regression", "SVM (Linear)"]):
        scores = evaluation[name]
        with col:
            st.markdown(f"**{name}**")
            m1, m2 = st.columns(2)
            m1.metric("Accuracy", f"{scores['accuracy']*100:.2f}%")
            m2.metric("Precision", f"{scores['precision']*100:.2f}%")
            m3, m4 = st.columns(2)
            m3.metric("Recall", f"{scores['recall']*100:.2f}%")
            m4.metric("F1-score", f"{scores['f1']*100:.2f}%")
            st.caption(
                f"درست: {scores['correct']} | اشتباه: {scores['wrong']}  •  "
                f"TN: {scores['tn']} | FP: {scores['fp']} | "
                f"FN: {scores['fn']} | TP: {scores['tp']}"
            )


    st.markdown('<div class="section-title">ماتریس درهم‌ریختگی هر الگوریتم</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">این ماتریس‌ها بر اساس پیش‌بینی‌های اعتبارسنجی متقاطع ۵ بخشی محاسبه شده‌اند.</div>',
        unsafe_allow_html=True
    )
    matrix_cols = st.columns(2)
    for col, name in zip(matrix_cols, ["Logistic Regression", "SVM (Linear)"]):
        with col:
            render_confusion_matrix(name, evaluation[name])

    st.caption(
        f"دیتاست: {len(data)} نمونه و {len(FEATURES)} ویژگی ورودی. "
        "کلاس مثبت: CKD. این نتایج پژوهشی هستند و تضمین عملکرد روی داده‌های جدید نیستند."
    )


if __name__ == "__main__":
    main()
