# The Newsvendor Problem

$$
\begin{align*}
\min_{x} \quad & c x + \mathbb{E}[ Q(x, d) ] \\
\text{s.t.} \quad &Q(x,d) = \min_{y,z} \{- q y - r z\} \\
& 0 \le x \leq u \\
& y \leq d, d \sim \Psi \\
& y + z \leq x \\
& y,z \geq 0 \\
& q > c > r \in \mathbb{R}^3
\end{align*}
$$

...

$$
\begin{align*}
\mathbb{E}[ Q(x, d) ]
    &= \int_{\psi} p_{\psi} (-q \cdot y - r \cdot z ) \; dy \\ 
    &\therefore z \le x - y \\
    &= \int_{\psi} p_{\psi} (-q \cdot y - r \cdot (x - y) ) \; dy \\
    &\therefore q > r 
    
    \begin{array}{ll}
        & \text{if } \psi \lt x, \; x - y = 0 \rightarrow y = x \\
        & \text{else, } \psi \ge x, \; y = \psi  \\
    \end{array} \\

    & y^{\star} = \text{min}(x, \psi) \; 
        \therefore z^{\star} = \text{max}(x - \psi, 0)


\end{align*}
$$