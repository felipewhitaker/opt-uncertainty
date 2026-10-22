$$
\begin{aligned}
\max_{q,\,a,\,w,\,r} \quad & -cq - a + \sum_{k=1}^{K} \pi_k \big(p\,w_k + s\,r_k\big) \\
\text{s.t.}\quad & w_k \le \xi_k + z && \forall k \quad (\text{demand cap})\\
& w_k + r_k = q && \forall k \quad (\text{flow balance})\\
& z \le g(a) = \alpha\left(1 - e^{-\beta a}\right) && (\text{uplift})\\
& 0 \le q \le q_{\max},\quad 0 \le a \le A_{\max},\quad w, r \ge 0
\end{aligned}
$$