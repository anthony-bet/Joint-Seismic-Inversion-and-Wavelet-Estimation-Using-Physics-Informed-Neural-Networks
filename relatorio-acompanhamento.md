**Relatório de acompanhamento — inversão sísmica 4D com registro aprendido**

Atualizado em 17/12/2026. Este relatório descreve os fundamentos, a implementação e os resultados da inversão conjunta da velocidade da onda P, da wavelet e do deslocamento temporal entre dois levantamentos do conjunto UNISIM. A seção 8 acompanha as execuções de novembro de 2026 com registro aprendido. O [relatório científico sobre PINNs para inversão sísmica 4D](relatorio-pinn-4d/relatorio.md) reúne o histórico das configurações, os critérios de seleção e a avaliação das estimativas nos poços e nas seções sísmicas. A [versão em LaTeX](relatorio-pinn-4d/main.tex) contém o mesmo estudo.

O [artigo sobre inversão 4D com registro aprendido](relatorio-pinn-4d-e3/relatorio.md), também disponível em [LaTeX](relatorio-pinn-4d-e3/main.tex), investiga a recuperação das mudanças locais de velocidade na configuração E3, com extensão por zeros e L7. Seguindo a notação da EAGE, o artigo utiliza $\delta V_P$ para a variação de velocidade e $\Delta t$ para a variação intervalar. O [diagrama de treinamento](relatorio-pinn-4d-e3/figuras/fluxo.svg) mostra como os dois canais sísmicos, os perfis de poços e as referências da wavelet participam da inversão.

O [relatório sobre a estimativa de velocidade e o deslocamento das reflexões](relatorio-pinn-4d-sem-l7/relatorio.md), também disponível em [LaTeX](relatorio-pinn-4d-sem-l7/main.tex), examina as execuções de 3, 4 e 23 de novembro sem penalização direta da diferença sísmica. Nesse texto, $dt$ é a amostragem, $\Delta t$ é a variação intervalar e $\Delta V_p$ é a variação de velocidade.

O [relatório sobre a reconstrução da diferença sísmica](relatorio-pinn-4d-com-l7/relatorio.md), também em [LaTeX](relatorio-pinn-4d-com-l7/main.tex), analisa cinco treinamentos com L7 e detalha a execução de 5 de novembro, que apresentou o menor MAE de variação de velocidade nos poços de teste. A escolha da execução é retrospectiva. O modelo dessa data pressupunha correspondência temporal entre os eventos.

Hipóteses físicas, cálculos executados pelo código e resultados medidos são apresentados separadamente. Resultados dos artigos e da dissertação são referências metodológicas, não resultados reproduzidos por esse experimento.

**1. Objetivo e convenções**

O projeto estima a velocidade de propagação da onda P, denominada Vp, em dois momentos de um reservatório. O levantamento **base** fornece a referência inicial e o levantamento **monitor** representa o momento posterior. A diferença entre as sísmicas pode envolver mudanças de amplitude e deslocamentos temporais dos eventos. O modelo procura explicar conjuntamente esses efeitos e aprender a wavelet, o pulso que transforma a refletividade em uma resposta sísmica.

As saídas principais são Vp da base, a mudança de velocidade ΔVp, a alteração intervalar de tempo δt e uma wavelet compartilhada. Vp da monitora é calculado pela soma de Vp base e ΔVp. O termo **4D** designa o acompanhamento entre levantamentos; a rede processa traços individualmente, sem restrição lateral explícita. Um traço é uma sequência de amplitudes ao longo do tempo.

Vp e ΔVp são expressos em **m/s**. Os tempos são expressos em **ms de TWT**, tempo de ida e volta da onda. O intervalo entre amostras é dt, igual a 2 ms no experimento descrito. A região de interesse, abreviada **ROI**, é delimitada pelos horizontes usados na exportação dos dados. Os valores de referência de Vp, denominados labels, vêm dos perfis de poços selecionados para supervisão e avaliação.

| Quantidade | Coordenada temporal |
| --- | --- |
| Vp base, Vp monitora e ΔVp | Tempo da base, para comparar posições correspondentes. |
| δt e deslocamento acumulado S | Definidos sobre a coordenada da base. |
| Sísmica base reconstruída | Tempo da base. |
| Sísmica monitora reconstruída | Tempo nativo da monitora, preservando os deslocamentos relativos à base. |
| Monitora observada alinhada à base | Produto separado, reamostrado no tempo da base com o mapa aprendido. |

Chapéus distinguem previsões, como $\widehat v_b$ e $\widehat v_m$, dos valores de referência $v_b$ e $v_m$. Os subscritos b e m indicam base e monitora; δt e S designam os campos temporais estimados. **Sísmica observada** identifica a sísmica fornecida ao modelo; **sísmica sintética** identifica uma reconstrução produzida pelo operador. Usar uma base sintética no auxiliar significa usar a base reconstruída pelo próprio modelo.

**2. Fundamentos teóricos e origem das adaptações**

| Referência | Contribuição para o projeto | Distinção necessária |
| --- | --- | --- |
| [Alfarraj e AlRegib, 2019](../papers/alfarraj2019.pdf), pp. SE238–SE243, Eqs. (4)–(9), Figs. 3–4 | Combinar poucos exemplos de propriedades nos poços com reconstrução sísmica em muitos traços; motivação da arquitetura CNN–GRU. | O artigo estima impedância elástica e fornece a wavelet ao operador. |
| [Dissertação de Anthony Bet](../papers/dissertacao_final.pdf), seções 4.2–4.4, pp. impressas 33–40 | Aprender a wavelet por espectro de amplitude e fase, com suavização e regularização espectral. | Os experimentos históricos são de impedância acústica; seu GradNorm não é o balanceador atual. |
| [Referência EAGE de inversão 4D](../papers/EAGE_SeismicInversion_BLI4D.pdf), PDF pp. 1–2, Eqs. (1)–(8) | Relações entre Vp, amplitudes sísmicas e variação dos intervalos de tempo. | O artigo usa inversão bayesiana, wavelet fornecida e registro prévio. O código atual aprende wavelet e registro e não calcula uma posterior bayesiana. |

O projeto reúne essas ideias em uma **inversão semissupervisionada com restrição física**: os poços ensinam os valores das propriedades e a sísmica restringe o que essas propriedades devem produzir. Aqui, o caráter informado por física vem do operador de refletividade/convolução e da relação velocidade–tempo; não há solução explícita da equação da onda.

**3. Operador físico: de Vp à sísmica**

**Primeiro, obter as duas velocidades.** A rede estima Vp da base e sua mudança 4D. A velocidade da monitora é calculada amostra a amostra:

$$
\widehat v_m[k]=\widehat v_b[k]+\widehat{\Delta v}[k].
$$

Aqui, $k$ identifica uma amostra na coordenada temporal da base. Tanto $\widehat v_b$ quanto $\widehat v_m$ permanecem nessa coordenada para comparar posições correspondentes. Já $\widehat{\Delta v}[k]$ representa a mudança entre levantamentos naquela posição.

**Segundo, converter contrastes de velocidade em coeficientes de reflexão.** Uma interface refletora representa uma mudança de propriedades entre regiões vizinhas. No modelo discreto, cada variação de Vp entre amostras fornece um coeficiente de reflexão aproximado. Antes da convolução, ele pode ser entendido como um impulso: sua amplitude representa a intensidade e o sinal da reflexão, e sua posição temporal indica onde a wavelet será centrada.

Na incidência normal, a reflexão depende do contraste de impedância acústica $Z=\rho v$, onde Z é a impedância, ρ é a densidade e v é a velocidade de onda P. Na ausência de densidade observada no ajuste, adota-se a relação de Gardner:

$$
\rho=c\,v^{1/4}.
$$

A constante $c$ depende das unidades adotadas e se cancela na variação relativa usada nessa aproximação. Para pequenas mudanças entre regiões vizinhas, essa hipótese fornece $d\rho/\rho=\tfrac14\,dv/v$. Aplicando-a à aproximação de pequenos contrastes para a reflexão:

$$
r\approx\frac12\left(\frac{dv}{v}+\frac{d\rho}{\rho}\right)
=\frac12\left(1+\frac14\right)\frac{dv}{v}
=\frac58\frac{dv}{v}.
$$

Esse é o fundamento do coeficiente 5/8 da referência EAGE, PDF p. 1, Eqs. (1)–(2). Usar a mesma relação nos dois levantamentos é uma hipótese física; ela não demonstra que Gardner descreva todas as mudanças de densidade causadas pela produção.

O código aplica essa aproximação às diferenças entre amostras vizinhas, separadamente para cada levantamento:

$$
\begin{aligned}
r_b[k]&=\frac58\frac{\widehat v_b[k+1]-\widehat v_b[k]}{\widehat v_b[k]},\\
r_m[k]&=\frac58\frac{\widehat v_m[k+1]-\widehat v_m[k]}{\widehat v_m[k]}.
\end{aligned}
$$

Substituindo a definição de Vp da monitora, fica explícito onde entra $\widehat{\Delta v}$:

$$
r_m[k]=\frac58\,
\frac{
\widehat v_b[k+1]-\widehat v_b[k]+\widehat{\Delta v}[k+1]-\widehat{\Delta v}[k]
}{\widehat v_b[k]+\widehat{\Delta v}[k]}.
$$

Portanto, **a mudança 4D modifica o contraste entre amostras vizinhas e o denominador usado no cálculo**. O coeficiente de reflexão é recalculado a partir do perfil completo da monitora. É importante distinguir $\widehat v_m[k+1]-\widehat v_m[k]$, um contraste dentro do mesmo levantamento, de $\widehat{\Delta v}[k]=\widehat v_m[k]-\widehat v_b[k]$, a mudança entre levantamentos.

Por exemplo, considere duas amostras vizinhas, com velocidades em m/s:

| Amostra | Vp base | ΔVp | Vp monitora = base + ΔVp |
| --- | ---: | ---: | ---: |
| $k$ | 3000 | 0 | 3000 |
| $k+1$ | 3300 | −150 | 3150 |

Os coeficientes calculados são:

$$
r_b[k]=\frac58\frac{3300-3000}{3000}=0{,}0625,
\qquad
r_m[k]=\frac58\frac{3150-3000}{3000}=0{,}03125.
$$

Neste exemplo didático, o contraste de Vp diminuiu e a amplitude do coeficiente da monitora ficou pela metade, antes de qualquer shift ou convolução. Os coeficientes são adimensionais. A implementação atribui cada coeficiente à amostra superior $k$, usa $v[k]$ no denominador e não divide a diferença por dt. A última interface é desconhecida e recebe zero como placeholder, sem ser pontuada como uma interface conhecida.

**Terceiro, posicionar as reflexões no tempo da monitora.** A refletividade $r_m$ foi calculada na coordenada temporal da base, mas a sísmica monitora observada está em seus tempos de aquisição. O mapa aprendido reposiciona cada coeficiente usando:

$$
t_m[k]=t_b[k]+S[k].
$$

O tempo $t_b[k]$ identifica a interface na coordenada da base, e $t_m[k]$ é seu tempo previsto na monitora. S positivo atrasa a reflexão e S negativo a antecipa. Cada interface usa seu valor local de S, permitindo deslocamentos diferentes ao longo do traço.

A amplitude transportada é o coeficiente $r_m[k]$, já calculado com a mudança de Vp. A posição de destino depende do deslocamento acumulado S. O código deposita essa amplitude entre as duas amostras vizinhas do tempo de destino, com pesos lineares; o resultado é a refletividade na grade nativa da monitora, $r_m^{\mathrm{nat}}$. A soma das amplitudes depositadas é preservada para interfaces interiores, mas a deposição fracionária pode suavizar a resposta. Essa operação atua na representação temporal das reflexões; não altera a geometria em profundidade. Mesmo com uma interface praticamente na mesma profundidade, uma mudança de velocidade no caminho de propagação pode alterar seu tempo de ida e volta.

Como exemplo de deposição subamostral, se o coeficiente de 0,03125 calculado para a monitora tiver como destino 2104 ms, ele cairá entre as amostras 2103 e 2105 ms da grade de 2 ms. O código distribui metade em cada uma:

$$
0{,}015625\ \text{em }2103\ \mathrm{ms},
\qquad
0{,}015625\ \text{em }2105\ \mathrm{ms}.
$$

A soma continua sendo 0,03125. O transporte não divide as amplitudes pelo estiramento temporal; coeficientes levados para fora do registro finito são descartados. As margens de validade das perdas reservam suporte para a wavelet e o deslocamento máximo.

Há duas quantidades temporais diferentes: **δt é a alteração de um intervalo entre amostras; S é o deslocamento acumulado de um evento**. O código usa $S[0]=0$ e $S[k]=\sum_{j=0}^{k-1}\delta t[j]$. A soma é contínua no contexto exportado, sem reiniciar nos limites da região de interesse.

**Quarto, aplicar a wavelet para gerar a sísmica.** O mesmo pulso aprendido $w$ é usado nos dois levantamentos:

$$
\begin{aligned}
\widehat s_b[n]&=\sum_k r_b[k]\,w[n-k],\\
\widehat s_m[n]&=\sum_j r_m^{\mathrm{nat}}[j]\,w[n-j].
\end{aligned}
$$

Aqui, $n$ identifica uma amostra da sísmica de saída e $w[\ell]$ representa a wavelet no lag $\ell$, com centro em lag zero. Cada coeficiente produz uma cópia da wavelet, multiplicada por sua amplitude e posicionada no tempo correspondente. As contribuições de todas as interfaces se somam, podendo se reforçar ou se cancelar.

Continuando o exemplo, se a interface com $r_m=0{,}03125$ estiver em 2101 ms na coordenada da base e tiver $S=+4$ ms, ela será posicionada em 2105 ms na monitora. Sua contribuição será $0{,}03125\,w(t-2105\ \mathrm{ms})$. Assim, **Vp e ΔVp determinam os coeficientes; S determina seus tempos; a wavelet transforma esses coeficientes em formas de onda sísmicas**. A sísmica é sintetizada ao final dessa sequência. O tempo 2105 ms marca o lag zero da wavelet dessa contribuição; seu pico máximo pode ocorrer em outro tempo, dependendo da fase e da forma do pulso.

Sob a hipótese adicional de intervalos de profundidade aproximadamente constantes, a restrição física exige coerência entre velocidades e alteração intervalar de tempo:

$$
\frac{\widehat v_m}{\widehat v_b}\left(1+\frac{\delta t}{dt}\right)\approx1.
$$

Assim, aumento de velocidade corresponde a redução do intervalo de tempo. Compactação não está representada separadamente. No export UNISIM deste experimento, adota-se ausência de mudanças acima da ROI, no contexto superior predominantemente de água. A âncora S=0 e essa condição superior são hipóteses específicas desse conjunto.

**Cálculo de δt a partir de ΔVp, dz e dt.** A relação foi conferida em 23/11/2026 na [referência EAGE](../papers/EAGE_SeismicInversion_BLI4D.pdf), PDF p. 2, Eqs. (4)–(6), e nos operadores atuais. Nesta derivação, $\Delta v=v_m-v_b$ é a mudança entre levantamentos, $dz$ é a espessura física de um intervalo, $dt$ é sua duração na base e $\delta t$ é a mudança dessa duração. $dz$ não designa uma mudança de espessura. Assume-se propagação vertical 1D, velocidades intervalares positivas e a mesma espessura nos dois levantamentos. Com $dz$ em metros, velocidades em m/s e tempos em segundos de TWT:

$$
dt=\frac{2\,dz}{v_b},
\qquad
dt+\delta t=\frac{2\,dz}{v_b+\Delta v}.
$$

O fator 2 representa ida e volta. O texto anterior à Eq. (5) do EAGE escreve as velocidades como razões $dz/dt$, sem explicitar esse fator. Para espessura física e TWT adotamos a conversão acima; o fator comum se cancela na razão entre levantamentos, preservando a relação logarítmica da Eq. (5). Isolando o incremento temporal:

$$
\boxed{\delta t
=dt\left(\frac{v_b}{v_b+\Delta v}-1\right)
=-dt\,\frac{\Delta v}{v_b+\Delta v}.}
$$

Essa expressão é exata no modelo cinemático descrito, sem linearizar a mudança de velocidade. Se $v_b$ não for uma entrada explícita, pode ser obtida por $v_b=2\,dz/dt$, fornecendo a forma com as três quantidades solicitadas:

$$
\boxed{\delta t=-\frac{dt^2\,\Delta v}{2\,dz+dt\,\Delta v}.}
$$

A forma por diferença de durações também pode ser escrita como $\delta t=-dt+2\,dz/v_m=-dt+2\,dz/(v_b+\Delta v)$, com tempos em segundos de TWT. O denominador é a velocidade completa da monitora. Na notação $v_m=dz/(dt+\delta t)$ empregada no texto do EAGE, o isolamento algébrico fornece $\delta t=-dt+dz/v_m$. Substituir esse denominador por $\Delta v$ confunde a velocidade com sua mudança entre levantamentos: a expressão $-dt+dz/\Delta v$ diverge quando $\Delta v\to0$, embora o incremento físico deva tender a zero para espessura constante. Essa distinção foi conferida em 23/11/2026; o fator de TWT deve ser tratado conforme a definição de $dz$ e de tempo.

Para os tempos em **ms**, como no código, a conversão deve ser explícita:

$$
v_b=\frac{2000\,dz}{dt_{\mathrm{ms}}},
\qquad
\boxed{\delta t_{\mathrm{ms}}
=-\frac{dt_{\mathrm{ms}}^2\,\Delta v}
{2000\,dz+dt_{\mathrm{ms}}\,\Delta v}.}
$$

O número 2000 combina o fator 2 do TWT com a conversão de segundos para milissegundos. Se $v_b$ já estiver disponível em m/s, basta usar $\delta t_{\mathrm{ms}}=-dt_{\mathrm{ms}}\Delta v/(v_b+\Delta v)$. É necessário $v_b+\Delta v>0$, garantindo $dt+\delta t>0$. Para $|\Delta v|\ll v_b$, a aproximação de primeira ordem é $\delta t\approx-dt\,\Delta v/v_b$.

Por exemplo, $dz=3$ m e $dt=2$ ms correspondem a $v_b=3000$ m/s. Um aumento ilustrativo $\Delta v=150$ m/s fornece $v_m=3150$ m/s e $\delta t=-0{,}095238$ ms por intervalo; a aproximação linear daria $-0{,}1$ ms. Após 100 intervalos iguais, o evento na borda inferior teria $S=-9{,}52381$ ms, com datum superior zero. São valores didáticos, sem avaliação de dados UNISIM.

A integração é necessária para obter o deslocamento de eventos. Na convenção discreta do projeto, $\delta t[k]=S[k+1]-S[k]$ e $S[k]=S[0]+\sum_{j<k}\delta t[j]$. A distinção é consistente com [Nguyen, MacBeth e Mangriotis (2017), Eq. (1), PDF p. 3](https://etlp.hw.ac.uk/wp-content/uploads/2017_Nguyen.pdf.pdf), que expressa o shift acumulado como a integral de $v_b/(v_b+\Delta v)-1$ no tempo da base. Essa discretização é a interpretação física adotada no projeto; o EAGE não a escreve explicitamente, conforme a [revisão da Eq. (5)](revisao-equacao-5.md).

Se as espessuras mudarem, defina $\varepsilon_z=(dz_m-dz_b)/dz_b$, positiva para expansão. A mesma derivação fornece:

$$
\frac{\delta t}{dt}
=\frac{1+\varepsilon_z}{1+\Delta v/v_b}-1
\approx\varepsilon_z-\frac{\Delta v}{v_b}.
$$

A aproximação final exige pequenas mudanças relativas de espessura e velocidade. Portanto, $\Delta v$, $dz_b$ e $dt$ só determinam o incremento sem outra informação quando a espessura monitora é conhecida ou se assume $dz_m=dz_b$. A relação não identifica separadamente compactação desconhecida.

Na verificação numérica de 23/11/2026, oito casos ilustrativos, incluindo mudanças positivas, negativas e nulas, confirmaram a equivalência das formas dimensional, em ms e por razão de velocidades. Em float64, o maior resíduo em `physical_residual` foi $1{,}11\times10^{-16}$ e em `tau_residual`, $7{,}91\times10^{-16}$. A fórmula e sua integração também reproduziram o exemplo existente em [time_shift_demo/core.py](../src/seismic_inversion/time_shift_demo/core.py), usando [interval_to_shift e physical_residual](../src/seismic_inversion/fourd/registration.py) e [tau_residual](../src/seismic_inversion/fourd/physics.py), no ambiente torch com Python 3.11.9, PyTorch 2.3.1 e NumPy 2.1.2. Isso verifica consistência algébrica e de unidades, não a exatidão das previsões em dados reais. No modelo atual, δt continua sendo previsto por uma cabeça independente e restringido por L6; a fórmula derivada descreve o valor que anula seu resíduo, antes de considerar os limites da parametrização. Esta conferência não alterou o modelo nem executou treinamento.

Conferência da implementação: `registered_forward` e `deposit_interfaces` em [registration.py](../src/seismic_inversion/fourd/registration.py), e `convolve_same` em [physics.py](../src/seismic_inversion/fourd/physics.py). O kernel é invertido antes de `conv1d` para realizar convolução matemática. As reconstruções são comparadas às sísmicas observadas somente nas máscaras válidas de suporte; os labels de Vp continuam na coordenada da base.

**4. Implementação e caminhos da informação**

O encoder é o bloco que extrai atributos das entradas. Ele combina redes neurais convolucionais (CNNs), que analisam padrões locais em diferentes escalas temporais, e unidades recorrentes com portas (GRUs), que incorporam contexto ao longo do traço. As cabeças são os ramos que transformam esses atributos nas propriedades, nos intervalos de tempo e no espectro da wavelet.

```mermaid
flowchart TB
    INPUT["Sísmica base e monitora original"] --> ENC["Encoder CNN + GRU"]
    ENC --> PROP["Cabeça de propriedades"]
    ENC --> TIMEHEAD["Cabeça temporal"]

    PROP --> VB["Vp base"]
    PROP --> DV["ΔVp com sinal<br/>limitado em relação a Vp base"]
    VB -->|escala| DV
    VB --> VM["Vp monitora = Vp base + ΔVp"]
    DV --> VM

    TIMEHEAD --> DT["δt intervalar efetivo"]
    DT --> SHIFT["Integração contínua de δt<br/>S acumulado, com S inicial = 0"]

    VB --> RB["Refletividade base<br/>r base: Gardner 5/8"]
    VM --> RM["Refletividade monitora<br/>r monitora: Gardner 5/8<br/>ainda no tempo da base"]
    RM --> DEPOSIT["Reposicionar coeficientes<br/>t monitora = t base + S"]
    SHIFT --> DEPOSIT

    REF["Referências sísmicas fixas<br/>somente de treino"] --> WHEAD["Encoder com pesos compartilhados<br/>+ cabeça espectral"]
    WHEAD --> W["Wavelet compartilhada w"]

    RB --> SB["Convolução com w<br/>Sísmica base reconstruída<br/>no tempo da base"]
    W --> SB
    DEPOSIT --> SM["Convolução com w<br/>Sísmica monitora reconstruída<br/>no tempo nativo da monitora"]
    W --> SM

    SB --> L3["L3: comparar com<br/>sísmica base observada"]
    SM --> L4["L4: comparar com<br/>monitora original observada"]
    SB --> DIFF["Diferença: monitora reconstruída<br/>menos base reconstruída"]
    SM --> DIFF
    DIFF --> L7["L7: comparar com a diferença observada<br/>nos tempos de aquisição"]

    VB -.-> L6["L6: coerência física entre<br/>Vp base, Vp monitora e δt"]
    VM -.-> L6
    DT -.-> L6

    classDef velocity fill:#e8f1fb,stroke:#356899,color:#16324f
    classDef timing fill:#fff0df,stroke:#ac641a,color:#60380e
    classDef wavelet fill:#f0e9fa,stroke:#8054a6,color:#472961
    classDef seismic fill:#e6f4ed,stroke:#377657,color:#1c4932
    classDef loss fill:#fff7d7,stroke:#947623,color:#554311
    class VB,DV,VM velocity
    class TIMEHEAD,DT,SHIFT timing
    class REF,WHEAD,W wavelet
    class SB,SM,DIFF seismic
    class L3,L4,L6,L7 loss
```

As setas contínuas mostram como as previsões são usadas para construir as sísmicas. A seta de Vp base para ΔVp indica que a parametrização usa Vp base para escalar o contraste e limitar sua magnitude relativa. As pontilhadas mostram a ligação adicional de Vp e δt pela parcela física L6 da função de custo. A cabeça temporal estima δt; L6 exige que ele seja coerente com as velocidades. O δt mostrado é o intervalo efetivo após os limites do modelo, cuja integração produz S.

Os destinos de cada saída, incluindo as perdas que usam os poços, são:

| Informação | Caminho na reconstrução | Onde também é comparada ou restringida |
| --- | --- | --- |
| **Vp base** | Gera a refletividade base, escala a parametrização de ΔVp e entra na soma que forma Vp monitora. | L1 compara com Vp base dos poços; L6 relaciona os dois Vp a δt. |
| **ΔVp** | Soma-se a Vp base para formar Vp monitora; por esse caminho altera a refletividade e a sísmica da monitora. | L8 compara diretamente com a diferença pareada dos labels. L2/L4/L6/L7 também dependem dele através de Vp monitora. |
| **Vp monitora** | Gera seus próprios coeficientes de reflexão, ainda na coordenada da base; esses coeficientes são reposicionados por S antes da convolução. | L2 compara com Vp monitora dos poços; L6 usa a razão entre as velocidades. |
| **δt e S** | δt é integrado para obter S; S define onde depositar cada coeficiente da monitora no tempo de aquisição. | L6 usa δt intervalar. L4/L7 dependem do reposicionamento por S. S também alimenta o ramo auxiliar L9 e o produto de alinhamento descritos abaixo. |
| **Wavelet** | A mesma wavelet é convolvida com as duas refletividades, após o transporte temporal no ramo monitor. | L5 regulariza seu espectro; L3/L4/L7 recebem suas consequências nas sísmicas. O ramo auxiliar com base sintética também depende dela. |

No **ramo auxiliar L9**, a sísmica base reconstruída e S são usados para deformar a forma de onda da base para o tempo da monitora e medir correlação local com a monitora observada. No **produto de alinhamento**, S e a monitora observada são usados para produzir a monitora real alinhada à base. São dois destinos adicionais de S; a sísmica monitora reconstruída do diagrama permanece no **tempo nativo da monitora**.

O diagrama mostra os caminhos de cálculo. Na retropropagação, as perdas enviam gradientes pelos caminhos diferenciáveis correspondentes para atualizar os parâmetros da rede e da wavelet. Como o encoder compartilha pesos, uma parcela da função de custo também pode afetar outras previsões nas atualizações seguintes.

As GRUs são bidirecionais, incorporando contexto de ambos os sentidos do traço. São **dois canais de entrada**, base e monitora original. Os dois Vp e seus labels ficam na coordenada temporal da base; os labels não são deslocados.

A wavelet é construída a partir de oito referências sísmicas fixas de treino, com espectro de amplitude aprendido, suavização gaussiana de cinco bins e fase constante aprendida. A componente DC, de frequência zero, é fixada em zero e a amplitude temporal não recebe normalização arbitrária. É compartilhada pelos levantamentos e não depende da composição do minibatch principal. Sua duração configurada é 0,2 s: 101 amostras com dt=2 ms. Não há um modelo explícito de baixa frequência fornecido como entrada; tendências de Vp também dependem da supervisão dos poços.

No experimento descrito, os limites iniciais são 12 ms para S acumulado, 0,25 de dt para os incrementos temporais brutos e 0,5 de Vp base para a magnitude de ΔVp. Os incrementos passam por integração, limitação suave do acumulado e diferenças para obter δt efetivo. A construção preserva intervalos positivos e um mapa temporal crescente. Esses limites são controles numéricos configuráveis; não foram escolhidos usando o shift de referência.

ΔVp e δt são fixados em zero acima da primeira amostra da ROI. S começa em zero na primeira amostra originalmente exportada: o relógio começa em 1959 ms no export de 10/11, em 1969 ms no primeiro export de 19/11 e em 1937 ms no export ampliado das 13:19, enquanto o shift inicial permanece zero. A integração é contínua, sem reiniciar nas bordas da ROI. O modelo exige dados contínuos dentro da janela exportada. No modo histórico `valid`, as máscaras de reconstrução excluem as margens da wavelet, interpolação e máximo shift independentemente da previsão. No modo `zero_padding`, essas margens passam a ser preenchidas internamente com amplitude zero, conforme a hipótese de fronteira descrita abaixo.

**Padding com zeros e preservação da janela de avaliação.** Em 19/11/2026, o pesquisador autorizou substituir a exclusão das bordas por preenchimento externo de amplitude zero. A configuração preparada é [unisim_train_4d_padded_20261119.yaml](../configs/unisim_train_4d_padded_20261119.yaml), com `registration.boundary_mode: zero_padding` e o export das 13:19. Os templates nativos também habilitam esse modo; configurações e checkpoints sem a opção preservam `valid`, permitindo rastrear os resultados históricos.

O número de amostras adicionadas de cada lado considera o suporte da wavelet e a reserva do registro:

$$
p=\frac{K-1}{2}+\left\lceil\frac{S_{\max}}{h}\right\rceil+2
 =50+6+2=58,\qquad ph=116\;\mathrm{ms},
$$

onde $K=101$ é o comprimento da wavelet, $h=2$ ms é a amostragem e $S_{\max}=12$ ms é o limite configurado de shift. As duas amostras adicionais mantêm a reserva numérica de interpolação. A extensão é feita depois de ajustar as estatísticas apenas nos dados autorizados de treino. Para inserir amplitude física zero na entrada normalizada, usa-se $(0-\mu_s)/\sigma_s$; no conjunto verificado, esse valor é aproximadamente −0,00798025. As referências sísmicas da wavelet passam pela mesma extensão interna. O encoder trabalha com 169+2×58=285 amostras; suas características são recortadas à janela original antes das cabeças de Vp, δt e wavelet. Os arrays originais, labels, estatísticas e splits não recebem novas observações.

No operador físico, calcula-se a refletividade dos Vp positivos na janela original e estende-se essa refletividade por zeros. A interface após a última amostra é fixada em zero por essa hipótese de fronteira. O shift é prolongado de forma constante fora da janela, sem criar incrementos adicionais ou mudar S=0 na primeira amostra original. O transporte da monitora ocorre na grade ampliada **antes da convolução e do recorte final**. Assim, um coeficiente deslocado para fora da janela original ainda pode contribuir para dentro dela pelos lóbulos da wavelet; ele não é descartado antecipadamente. O warping auxiliar e o alinhamento da monitora também usam extensão de amplitude zero. Nenhum Vp é preenchido com velocidade zero.

L3/L4 mantêm suas zonas de treinamento, sem a erosão das bordas nesse modo. A monitora continua usando a zona dilatada para acomodar o transporte, e L7 usa o suporte comum. L1/L2/L8 e a seleção do checkpoint continuam nos labels válidos de Vp; L6 mantém a ROI e exclui o último intervalo, que não possui amostra seguinte; L9 conserva sua definição de correlação local e janelas válidas. As máscaras de treino não dependem do shift previsto. As amostras artificiais de padding não são alvos nem entram nas médias das perdas.

A avaliação sísmica final em `metrics.json/reconstruction` e as figuras do novo modo cobrem **toda a janela original de 1937–2273 ms**, incluindo seus extremos. `reconstruction_roi` guarda separadamente os erros no suporte sísmico de treinamento, com a zona dilatada na monitora. As métricas de Vp só podem avaliar os labels conhecidos; mostrar previsões no contexto não cria Vp de referência. As figuras `seismic_x_twt`, `inversion_x_twt`, δt/S, alinhamento e poço de treino usam a janela original completa. As estatísticas de δt/S continuam resumindo a ROI. Os títulos/manifestos identificam a hipótese de contexto externo nulo, e os gráficos históricos não são reescritos.

Todos os arrays e SEG-Y mantêm exatamente o eixo temporal do viewer, com 169 amostras; o padding não aparece como tempo extra nos produtos. No novo modo, `seismic_valid_mask.npy` indica o suporte de avaliação da janela completa, e `seismic_roi_valid_mask.npy` preserva o suporte usado pelas perdas. A exportação gera **15 SEG-Y**: os 14 produtos nativos anteriores e `inversion_roi_mask.sgy`, que marca somente a zona entre horizontes. Vp base/monitora, ΔVp e os produtos sísmicos são exportados na janela completa; `inversion_valid_mask.sgy` indica esse suporte de saída. O `inversion_roi_mask.sgy` permite distinguir a zona de treinamento do contexto previsto. S continua acumulado, com âncora na primeira amostra original. Manifestos antigos permanecem com seus 14 produtos e máscaras anteriores.

**Evidência da implementação.** Passaram **59 testes 4D** em 19/11/2026, incluindo cinco novos testes de padding: amplitude física zero na normalização, preservação da ROI e do relógio, contribuição de interfaces deslocadas para fora da janela, warping sem extrapolar amplitudes e treino/recarga/inferência/exportação em SEG-Y com máscaras distintas. O teste integrado verifica os 15 produtos por leitura, com o mesmo eixo original, e impede acesso aos labels de teste. Também passaram os **34 testes do viewer**, preservando seu contrato de exportação. Um teste curto adicional com o export real usou CUDA, MAE, nove perdas, duas épocas, 64 traços sísmicos e quatro atualizações do otimizador, com W&B offline e geração das seis figuras. Teste final e inferência regional não foram executados nessa verificação.

Nessa verificação, os **37.292 traços autorizados** ficaram elegíveis sob a hipótese de contexto externo zero. Nos 245 traços de Y=7517385, **41.405 amostras originais por levantamento** ficaram disponíveis para avaliação; a ROI base conserva todas as suas 9.160 amostras e o suporte dilatado da monitora contém 13.080. Isso verifica cobertura e funcionamento do software, sem estabelecer precisão da inversão após apenas quatro atualizações. [Resumo reproduzível e hashes do código](../runs/zero_padding_20261119/verification.json), [script](../runs/zero_padding_20261119/verify.py), [log dos 59 testes](../runs/zero_padding_20261119/fourd_checks.log) e [figura sísmica sem exclusão das bordas](../runs/zero_padding_20261119/training/diagnostics/epoch_0002/seismic_x_twt.png).

O padding **assume** sinal/refletividade nulos fora da janela, sem recuperar medições ausentes. Por isso, evita a exclusão numérica de amostras e fixa uma condição de fronteira, mas não garante estimativas sem artefatos ou fisicamente corretas nas extremidades. Comparações com os experimentos anteriores devem declarar tanto a mudança do operador/rede quanto a nova população das métricas. A verificação curta foi seguida pela execução regional autorizada, descrita na seção 8; os treinos e produtos anteriores permanecem preservados.

**Regiões em branco no modo histórico `valid`.** A verificação de 19/11/2026 comparou os dados originais do export, sua ROI e as máscaras salvas na inferência, nos 245 traços da seção Y=7517385. Nesse modo, o `seismic_x_twt` aplica a mesma máscara de comparação à observação, à reconstrução e ao resíduo; amostras excluídas são substituídas por NaN apenas para desenhar a figura. Assim, sinal existente no export fica oculto. A entrada da rede conserva o contexto completo dessa janela; as perdas sísmicas e as métricas de reconstrução usam o suporte restrito mostrado no gráfico.

**Janela selecionada no viewer e ROI.** O pesquisador confirmou em 19/11/2026 que a máscara deve representar a zona entre os horizontes, enquanto a sísmica exportada deve preservar exatamente as amplitudes originais de toda a faixa temporal escolhida. No export das 13:19, tanto `requested_time_range_ms` quanto `exported_time_range_ms` são 1937–2273 ms; esses limites foram respeitados. A máscara `seismic_mask.npy` é construída separadamente por `interval_mask(time, top, base)` em [core.py](../src/seismic_inversion/viewer/core.py). Para cada posição X/Y, ela indica se o tempo está entre os horizontes daquele traço, dentro da janela selecionada. Selecionar 1937–2273 ms não torna a máscara verdadeira em toda essa faixa.

A interface foi ajustada para sempre exportar as amplitudes originais na janela selecionada. O controle **Mostrar apenas zona entre horizontes (prévia)** começa desmarcado e passou a afetar somente o mapa, as seções e a exibição dos poços; ele não encurta a janela, não zera arquivos exportados e não muda a grade de reamostragem dos poços. As máscaras da zona e dos labels continuam independentes. Os filtros X/Y, splits e margens físicas de reconstrução permanecem com suas regras anteriores. As funções Python de baixo nível conservam o modo opcional de recorte/zeramento; a interface chama explicitamente o modo de preservação do contexto. Nenhum export existente foi reescrito.

A verificação direta do conjunto das 13:19 comparou **6.303.362 amostras por levantamento** com os SEG-Y de origem, usando os índices de traços e os tempos absolutos. Não houve nenhuma diferença de amplitude entre fonte e NumPy nem entre NumPy e SEG-Y exportado. Fora da ROI, o export preserva 1.313.678 amostras não nulas na base e 1.302.960 na monitora. Esse resultado comprova a preservação do contexto nesse conjunto, sem constituir avaliação da inversão. [Verificação completa contra as fontes](../runs/seismic_mask_export_20261119_131929/source_verification.json) e [script reproduzível](../runs/seismic_mask_export_20261119_131929/verify_source.py).

Após a mudança da interface, **34 testes do viewer passaram em 19/11/2026**. A regressão nova aciona o caminho real de exportação da interface com a prévia ligada e desligada, para um levantamento e para o par base/monitor com headers embaralhados. O teste escolhe uma janela que inclui sinal fora da ROI, confirma que a máscara é falsa nessa região e verifica a preservação das amplitudes originais tanto em NumPy quanto em SEG-Y. Os testes de poços também confirmam que a grade de reamostragem permanece na janela completa ao alternar a prévia e que a validade dos labels continua restrita à zona. [Log final dos testes](../runs/seismic_mask_export_20261119_131929/viewer_checks_final.log). Essa validação verifica o contrato de preparação dos dados; não houve novo treinamento nem alteração das margens de suporte do modelo físico.

Com dt=2 ms e wavelet de 101 amostras, a convolução exige 50 amostras, ou 100 ms, de contexto de cada lado. Na base, a interface final desconhecida exige ainda uma amostra adicional na borda inferior. Na monitora, a erosão reserva 50+8=58 amostras de cada lado: os oito pontos adicionais resultam de $\lceil12/2\rceil+2$, combinando o limite de 12 ms de S com a reserva numérica de duas amostras. O cálculo usa esse limite configurado, independentemente do shift previsto. Na monitora, a ROI também é dilatada para acomodar o transporte dos eventos.

| Faixa temporal na seção de 19/11 | Primeiro tempo (ms) | Último tempo (ms) |
| --- | --- | --- |
| Janela efetivamente exportada e fornecida à rede | 1969 | 2273 |
| Envelope da ROI, variável com X | 2047 | 2245 |
| Suporte de borda da convolução base | 2069 | 2171 |
| Suporte de borda da convolução/registro da monitora | 2085 | 2157 |

As máscaras finais combinam essas condições, portanto nem toda amostra dentro de cada faixa está incluída. Na seção, **17,3% das amostras da ROI base** e **30,8% das amostras da ROI monitora** ficam fora de seus respectivos suportes de reconstrução. São percentuais da ROI dessa seção, não da região inteira. A diferença sísmica usa a interseção dos dois suportes. A recomputação das máscaras pelo operador físico coincidiu exatamente com as máscaras salvas na inferência. Mais de dez mil amostras com amplitude não nula por levantamento estavam ocultas na figura; os brancos não indicam que essas amostras tenham sido apagadas do export. [Comparação visual das quatro condições](../runs/seismic_mask_diagnostic_20261119/export_roi_support_comparison.png), [medidas](../runs/seismic_mask_diagnostic_20261119/diagnostic.json) e [script reproduzível sem labels](../runs/seismic_mask_diagnostic_20261119/diagnose.py).

Esse efeito decorre das máscaras e da falta de contexto suficiente para pontuar toda a ROI com o suporte atual. Aumentar a janela pode recuperar parte da cobertura quando houver amostras originais adicionais. O próprio par de fontes declarado no export termina em 2273 ms; reexportar não cria contexto posterior a esse limite. Alterar a duração da wavelet ou as margens exige reavaliar as hipóteses de suporte do operador. A inspeção não modificou o treinamento, as máscaras, os dados ou as imagens históricas do W&B.

**Verificação do export ampliado de 19/11 às 13:19.** O conjunto `viewer_4d_20261119_131929_551660` contém 37.298 traços e **169 amostras entre 1937 e 2273 ms**, com dt=2 ms. Ele acrescenta 32 ms de contexto superior ao export das 10:11, sem acrescentar contexto inferior. A verificação percorreu todos os traços: a máscara ROI coincide exatamente com os intervalos definidos pelos horizontes exportados; não há ROI vazia nem horizonte fora da janela. As sísmicas são finitas e preservam contexto (`temporal_filter: false`). XY, índices de origem, horizontes, máscaras no intervalo comum, amostras sísmicas no intervalo comum e splits 14/3/3 coincidem com o export anterior. Isso estabelece coerência do arquivo com os horizontes fornecidos, sem validar independentemente a interpretação desses horizontes.

Mantendo a wavelet e o limite de S do treinamento anterior, o suporte de borda da base passa a **2037–2171 ms** e o da monitora a **2053–2157 ms**. A ROI da seção Y=7517385 continua com envelope **2047–2245 ms**. Sua cobertura melhora, mas continua incompleta:

| Fração de amostras da ROI da seção excluídas do suporte sísmico | Export 10:11 | Export 13:19 |
| --- | --- | --- |
| Base | 17,3% | 9,8% |
| Monitora | 30,8% | 13,5% |

Na seção nova, a base não perde amostras da ROI pela borda superior; todas as suas 895 amostras excluídas ficam abaixo do suporte. Na monitora, 103 ficam acima e 1.132 abaixo. Para cobrir o topo de toda a ROI dessa seção com a margem atual de 116 ms, o início precisaria ser no máximo 1931 ms; o início em 1937 ms ainda deixa seis milissegundos de insuficiência no ponto mais alto. Essa condição vale para a seção especificada, não para todos os traços regionais.

Na região inteira, a ROI tem envelope **2001–2247 ms**; **9,0%** das amostras da ROI base e **15,9%** das da ROI monitora continuam fora de seus respectivos suportes. Com as mesmas regras de exclusão de poços reservados e suporte comum, 36.423 dos 37.292 traços autorizados seriam elegíveis para treinamento, contra 36.157 anteriormente; 869 ainda não têm suporte suficiente. Esses são cálculos de elegibilidade, sem executar um novo treino. A janela temporal mais longa melhora a cobertura superior, mas não recupera o contexto inferior ausente nas fontes. [Figura do novo export](../runs/seismic_mask_export_20261119_131929/new_export_mask_comparison.png), [auditoria completa e hashes](../runs/seismic_mask_export_20261119_131929/audit.json) e [script reproduzível sem leitura de labels](../runs/seismic_mask_export_20261119_131929/audit_export.py).

Para localizar o código: [model.py](../src/seismic_inversion/fourd/model.py) contém a rede; [registration.py](../src/seismic_inversion/fourd/registration.py), o transporte temporal e o operador nativo; [losses.py](../src/seismic_inversion/fourd/losses.py), a supervisão; [engine.py](../src/seismic_inversion/fourd/engine.py), o treino e a seleção; [native_inference.py](../src/seismic_inversion/fourd/native_inference.py), a inferência. O [README](../README.md) detalha execução e convenções.

**5. Função de custo e significado dos nove termos**

A função objetivo combina nove termos, chamados losses:

$$
\mathcal{L}(\theta;n)=\sum_{i=1}^{9}\lambda_i(n)L_i(\theta).
$$

Aqui, $\theta$ representa os parâmetros treináveis e $n$, a atualização do otimizador. Cada $L_i$ mede um desacordo; seu coeficiente $\lambda_i$ controla sua contribuição. O treino regional usa o **erro absoluto médio (MAE)**. Para escrever as expressões de forma compacta, definimos:

$$
E_M(e;a)=\frac{1}{|M|}\sum_{(p,k)\in M}\frac{|e[p,k]|}{a},
$$

onde $M$ reúne as amostras válidas de traço $p$ e tempo $k$, $e$ é o erro e $a>0$, sua escala. Assim, cada erro é uma média na própria população válida, e não uma soma que cresce com a quantidade de amostras. As escalas são calculadas exclusivamente no treino e ficam fixas na validação, no teste e na inferência. Em configurações com erro quadrático médio (MSE), o erro normalizado é elevado ao quadrado antes da média; L5, o cosseno e a correlação de L9 mantêm suas definições.

$E_M$ é a notação deste relatório para a MAE nas amostras válidas dividida pela escala a. Com a=1, é a MAE convencional nessa população. As máscaras $M_b^v$ e $M_m^v$ selecionam labels válidos de Vp; $M_b^s$ e $M_m^s$ selecionam o suporte válido das reconstruções sísmicas. Os alvos $s_b,s_m$ são as sísmicas observadas. As regras de cálculo das escalas estão reunidas na seção 6.

**L1 — Acertar Vp da base nos poços**

$$
L_1=E_{M_b^v}(\widehat v_b-v_b;a_{v_b}).
$$

Compara a velocidade prevista com os labels disponíveis nos poços de treino. Esses labels fornecem uma referência de valor absoluto de Vp que a reconstrução sísmica, sensível sobretudo aos contrastes, não determina de forma única.

O termo atua somente onde há label válido; cada amostra válida tem o mesmo peso na média.

**L2 — Acertar Vp da monitora nos poços**

$$
L_2=E_{M_m^v}(\widehat v_b+\widehat{\Delta v}-v_m;a_{v_m}).
$$

Compara a velocidade derivada da monitora com seus labels, também na coordenada temporal da base. Nenhum label é deformado pelo shift aprendido. O erro pode ajustar tanto Vp da base quanto ΔVp, pois ambos entram na soma.

As máscaras de L1 e L2 podem diferir conforme a disponibilidade dos labels.

**L3 — Reconstruir a sísmica base**

$$
L_3=E_{M_b^s}(\widehat s_b-s_b;\sigma_s)+\beta C_b,
\qquad \widehat s_b=w*r(\widehat v_b).
$$

O operador calcula a refletividade a partir do Vp previsto e a convolui com a wavelet aprendida. O resultado deve reproduzir a sísmica observada. Essa exigência utiliza muitos traços sem labels de Vp e ajusta tanto a rede de propriedades quanto a wavelet.

O primeiro termo mede erro de amplitude; $\sigma_s=a_s$ é a escala sísmica comum de treino, nas unidades de amplitude do export. O complemento $C_b$ é a média por traço de $1-\cos(\widehat s_b,s_b)$, calculada nas amostras válidas, com $\beta=0{,}01$. Ele favorece concordância de forma e sinal; a MAE continua necessária para controlar amplitude. Alvos de energia nula são excluídos do cosseno.

**L4 — Reconstruir a sísmica monitora original**

$$
L_4=E_{M_m^s}(\widehat s_m-s_m;\sigma_s)+\beta C_m,
\qquad \widehat s_m=w*\mathcal{T}_S[r(\widehat v_m)].
$$

$\mathcal{T}_S$ transporta as amplitudes das interfaces refletoras para seus tempos na monitora, usando o deslocamento acumulado $S$. Depois desse transporte, o código aplica a wavelet. A comparação acontece com a monitora original, em seu tempo de aquisição.

L4 precisa explicar simultaneamente as amplitudes e a posição temporal dos eventos. Por isso, envia gradientes para Vp, wavelet e cabeça de shift. A escala e o complemento cosseno seguem L3, mas o suporte válido é próprio da monitora.

**L5 — Regularizar o conteúdo espectral da wavelet**

$$
L_5=\frac{\sum_j\widetilde f_j A_j}{\sum_j A_j},
\qquad \widetilde f_j=\frac{j}{N_f-1}.
$$

$A_j$ é a amplitude espectral não negativa da wavelet, após suavização e remoção de DC; $N_f$ é a quantidade de bins. O código distribui os pesos de frequência $\widetilde f_j$ de 0 a 1 entre os bins disponíveis. Portanto, L5 mede um centroide espectral normalizado: mais amplitude nos bins altos aumenta a penalidade.

Esse termo introduz preferência por menor centroide espectral, em equilíbrio com a necessidade de reconstruir os dados. Não compara com uma wavelet de referência nem estabelece sua frequência correta. A suavização gaussiana pertence à construção da wavelet; a fase é aprendida principalmente pelas exigências de reconstrução, pois L5 não a penaliza diretamente. Nesta implementação, a normalização dos bins chega a 1 no último bin; com comprimento ímpar, ele fica ligeiramente abaixo da frequência de Nyquist.

**L6 — Manter coerência entre velocidade e alteração do intervalo de tempo**

$$
L_6=E_{M_{\mathrm{fis}}}\left(
\frac{\widehat v_m}{\widehat v_b}
\left(1+\frac{\widehat{\delta t}}{dt}\right)-1;1\right).
$$

O resíduo é adimensional e deve se aproximar de zero. Sob intervalos de profundidade aproximadamente constantes, a razão das velocidades deve compensar a razão dos intervalos de tempo. Por exemplo, um aumento de Vp de 10%, com $dt=2\ \mathrm{ms}$, corresponde a $\delta t\approx-0{,}182\ \mathrm{ms}$ quando a relação é satisfeita exatamente.

Aqui entra **δt intervalar**, não S acumulado. O termo usa a ROI comum, excluindo a última amostra, que não possui intervalo seguinte. Não usa shift de referência. Um valor pequeno demonstra coerência entre duas previsões; elas ainda podem estar conjuntamente erradas. A hipótese não representa compactação desconhecida, e penalizar esse produto não equivale a penalizar a diferença de logaritmos em escala ou gradientes.

**L7 — Reconstruir explicitamente a diferença sísmica**

$$
L_7=E_{M_b^s\cap M_m^s}\left[
(\widehat s_m-\widehat s_b)-(s_m-s_b);a_{\Delta s}\right].
$$

Mesmo com erros relativamente pequenos em cada levantamento, a mudança entre eles pode ser mal reproduzida. L7 aumenta a atenção dada a essa diferença, usando a escala própria do contraste sísmico. A subtração é feita no mesmo valor numérico de TWT $t$ dos dois levantamentos, na grade regular comum do export. Isso não significa que as amostras representem o mesmo evento geológico: os eventos da monitora original podem estar deslocados em relação à base.

A reconstrução base permanece em seu tempo de aquisição; a refletividade monitora, inicialmente calculada na coordenada da base, é transportada por S para o tempo nativo da monitora antes da convolução. Assim, L7 compara a diferença bruta entre as duas reconstruções com a diferença bruta entre as observações, ambas avaliadas na mesma grade numérica. A base não é deformada para essa subtração, e a monitora observada não é previamente alinhada à base. O S previsto influencia L7 pelo posicionamento dos eventos da monitora sintética. Essa coordenada foi conferida em [registered_forward e registered_physics_terms](../src/seismic_inversion/fourd/registration.py) em 23/11/2026.

Por exemplo, se um refletor ocorrer na base em 2100 ms e na monitora em 2096 ms, L7 ainda subtrai as amplitudes de ambas em 2100 ms; não associa automaticamente o pico de 2100 ms ao de 2096 ms. Esses números são ilustrativos. Portanto, a diferença contém efeitos de amplitude e de deslocamento temporal, sem representar isoladamente uma mudança de propriedade. L7 reaproveita os dados de L3/L4 para dar prioridade explícita à diferença; não é uma nova observação independente.

**L8 — Acertar diretamente ΔVp nos poços pareados**

$$
L_8=E_{M_b^v\cap M_m^v}\left[
\widehat{\Delta v}-(v_m-v_b);a_{\Delta v}\right].
$$

L1/L2 controlam velocidades absolutas; L8 dá prioridade explícita à mudança. Por exemplo, erros de +50 m/s na base e −50 m/s na monitora geram um erro de −100 m/s no contraste. A escala própria faz essa mudança importar mesmo quando é pequena comparada ao Vp absoluto.

O erro é calculado somente onde existem os dois labels válidos no tempo da base. Assim como L7, L8 reorganiza informação já disponível, modificando a prioridade do ajuste. Nesta versão, supervisiona ΔVp diretamente em m/s, em vez do contraste logarítmico usado em configurações anteriores.

**L9 — Auxiliar o alinhamento por semelhança local**

$$
L_9=\left\langle1-\rho_{\mathrm{local}}\bigl(
\mathcal{W}_S[\widehat s_b],s_m\bigr)\right\rangle_{M_9}.
$$

O código deforma no tempo a sísmica base sintética e compara sua forma com a monitora observada por correlação local normalizada (NCC), em janelas de nove amostras. $\rho$ é a correlação após remover as médias locais. Correlação +1 resulta em custo zero; correlação zero, custo 1; correlação −1, custo 2. A implementação estabiliza o denominador numericamente, usa janelas completas e exclui janelas sem variância observada suficiente; baixa variância prevista é penalizada.

O mapa $F(t)=t+S(t)$ leva tempo da base ao da monitora; $\mathcal{W}_S[\widehat s_b](u)=\widehat s_b(F^{-1}(u))$. Como a fonte atual é sintética, L9 pode ajustar shift, Vp e wavelet. L9 favorece concordância local, mas não exige igualdade de amplitudes nem compara com um shift conhecido. Mudanças reais na forma dos eventos limitam sua interpretação. Esse warping de waveform pode esticar a wavelet e é auxiliar; L4 mantém o transporte de interfaces antes da convolução.

**6. Normalização dos erros e cálculo das escalas**

A normalização expressa o erro em relação à variabilidade da quantidade ajustada. O modelo combina erros de Vp em m/s, erros sísmicos nas unidades de amplitude do export e resíduos físicos adimensionais. Dividir uma MAE por uma escala com a mesma unidade torna essa parcela adimensional.

Essa operação também define uma ponderação na função de custo:

$$
L_i=\frac{\operatorname{MAE}_i}{a_i},
\qquad
\lambda_i L_i=\frac{\lambda_i}{a_i}\operatorname{MAE}_i.
$$

Portanto, a escala a e o coeficiente λ atuam conjuntamente sobre a contribuição e os gradientes de cada erro. Uma escala constante positiva preserva os minimizadores de uma MAE isolada; no problema com várias perdas, muda o compromisso entre elas e pode alterar a trajetória do otimizador. O desvio dos alvos mede dispersão dos dados, não sua incerteza de medição. Usá-lo não constitui uma justificativa probabilística automática para os pesos; benefícios de precisão exigem comparação experimental.

As escalas são calculadas antes das atualizações da rede, a partir dos dados autorizados de treino. São constantes por experimento, não por traço ou minibatch, e ficam salvas no checkpoint para reutilização na validação, no teste e na inferência. O ReLoBRaLo modifica os coeficientes $\lambda_i$, não essas escalas.

A regra geral é usar o **desvio padrão da quantidade comparada**, com um piso quando necessário. O código usa o desvio padrão com divisor N:

$$
\mu_x=\frac1N\sum_{i=1}^{N}x_i,
\qquad
\operatorname{std}(x)=
\sqrt{\frac1N\sum_{i=1}^{N}(x_i-\mu_x)^2}.
$$

Os valores válidos são agrupados antes desse cálculo. Não se calcula uma média dos desvios por poço ou por traço; cada amostra válida contribui para a estatística agrupada. O piso evita amplificar excessivamente o erro quando a população tem pouca variabilidade.

**L1 e L2 — Vp nos poços de treino**

Para cada levantamento, são reunidas as amostras válidas dos respectivos labels dos poços de treino. A escala de um levantamento não usa os labels do outro:

$$
a_{v_b}=\max\!\left(
\operatorname{std}_{\mathrm{treino}}(v_b),
0{,}01\,\mu_{v_b}
\right),
\qquad
a_{v_m}=\max\!\left(
\operatorname{std}_{\mathrm{treino}}(v_m),
0{,}01\,\mu_{v_m}
\right).
$$

O piso é **1% da média de Vp daquele levantamento**. No treino regional, as médias foram 3195,60 e 3239,73 m/s, dando pisos de 31,96 e 32,40 m/s. Os desvios padrão foram maiores, de modo que as escalas efetivas foram **617,88 m/s para L1** e **595,43 m/s para L2**. Esses cálculos usam os labels dos 14 poços de treino, em suas máscaras válidas; não usam as previsões.

**L3 e L4 — Amplitudes sísmicas**

As amplitudes válidas da base e da monitora são reunidas em uma única população, usando a máscara ROI de cada levantamento e os traços autorizados de treino. Desse conjunto saem uma média e um desvio comuns:

$$
a_s=\sigma_s=
\max\!\left(
\operatorname{std}_{\mathrm{treino}}
\bigl(\operatorname{concat}(s_b|_{\mathrm{ROI}_b},s_m|_{\mathrm{ROI}_m})\bigr),
10^{-8}
\right).
$$

A concatenação acima agrupa todas as amostras válidas dos dois levantamentos, preservando sua multiplicidade. Portanto, há **uma escala comum**, e não uma escala por traço, por levantamento ou a média de dois desvios padrão. Seu valor registrado é **1,637991877**, nas unidades de amplitude do export. Essa escala divide a componente de MAE de L3/L4; os complementos de cosseno têm normalização própria.

**L7 — Diferença sísmica monitor−base**

Primeiro se calcula $d_s=s_m-s_b$ nas amostras em que ambas as máscaras ROI são válidas, preservando os tempos de aquisição. Depois:

$$
a_{\Delta s}=
\max\!\left(
\operatorname{std}_{\mathrm{treino}}(d_s),
f\,\sigma_s,
10^{-8}
\right),
\qquad f=0{,}01.
$$

A fração f é configurável. O piso relativo impede que uma diferença quase nula gere uma escala excessivamente pequena em relação à amplitude sísmica comum.

No treino regional, foram usadas **1.328.721 amostras válidas de diferença**. Seu desvio foi **0,541512979**, acima do piso $0{,}01\,\sigma_s\approx0{,}016379919$; portanto, o desvio definiu a escala. O desvio é calculado sobre a diferença pareada, não subtraindo os desvios dos dois levantamentos.

**L8 — Diferença de Vp nos poços pareados**

Nos poços de treino que possuem ambos os labels, seleciona-se a interseção de suas máscaras e calcula-se $d_v=v_m-v_b$. A escala é:

$$
a_{\Delta v}=
\max\!\left(
\operatorname{std}_{\mathrm{treino}}(d_v),
a_{\min}
\right),
\qquad a_{\min}=5\ \mathrm{m/s}.
$$

O piso é configurável em m/s. Nesta execução, havia **516 amostras pareadas válidas** e a escala foi **51,348571641 m/s**, acima do piso. Usar uma escala do próprio contraste permite que erros relativamente pequenos em m/s tenham relevância no ajuste de ΔVp.

**L6 — Resíduo físico adimensional**

L6 não recebe uma escala estatística estimada dos dados. Na notação E_M, usa **a=1**, pois já compara com zero um resíduo adimensional:

$$
e_{\mathrm{fis}}=
\frac{\widehat v_m}{\widehat v_b}
\left(1+\frac{\delta t}{dt}\right)-1.
$$

A divisão por dt pertence à relação física e torna a razão temporal adimensional; dt não é uma escala de erro ajustada por estatística.

**L5, L9 e os complementos de cosseno**

Essas parcelas não têm a forma MAE/a. L5 usa a razão entre o momento espectral de primeira ordem e a soma das amplitudes espectrais, com frequências normalizadas. L9 usa correlação local normalizada; os complementos de L3/L4 usam cosseno. Cada uma dessas expressões tem sua normalização interna.

Na implementação, os dois sinais de L9 também são divididos por $\sigma_s$ antes da correlação. Um fator comum cancela na correlação ideal; com as estabilizações numéricas e os limiares de energia, ele também define a escala numérica em que esses limiares operam. Não há uma escala adicional de erro a aprendida para L9.

**Escalas dos conjuntos de 10/11/2026 e 19/11/2026**

As escalas abaixo foram recalculadas exclusivamente no treino para o novo export de 19/11 e coincidiram com as da execução de 10/11. Essa coincidência não significa reutilização dos parâmetros de normalização: o recorte mudou o contexto exportado e a cobertura das perdas, mas preservou as estatísticas agrupadas nas máscaras utilizadas nesse ajuste. A verificação do novo conjunto está no [preflight](../runs/newexport_preparation_20261119/preflight.json).

| Parcela | Escala a | Unidade da escala |
| --- | ---: | --- |
| L1 | 617,879493 | m/s |
| L2 | 595,430362 | m/s |
| MAE de L3/L4 | 1,637991877 | Amplitude do export |
| L6 | 1 | Adimensional |
| L7 | 0,541512979 | Amplitude do export |
| L8 | 51,348571641 | m/s |
| L5/L9 e cossenos | Não usam MAE/a | Normalizações próprias |

Por exemplo, um erro de 10 m/s corresponde a aproximadamente 0,0162 em L1 e 0,1947 em L8, antes dos coeficientes $\lambda_i$. Com coeficientes iguais, o mesmo erro absoluto pesa cerca de 12 vezes mais no termo de ΔVp, pois representa uma fração maior de sua variabilidade. As escalas não garantem contribuições ou gradientes iguais entre perdas.

**Populações usadas nas estatísticas.** O ajuste da normalização exclui os locais dos poços de validação/teste e respeita filtros adicionais dos índices de treino exportados pelo viewer. No código atual, ocorre **antes** do filtro de suporte completo da wavelet/registro e de eventual limite de traços sísmicos dos pilotos. Nas duas exportações, as estatísticas sísmicas usam 37.292 traços autorizados. Na execução de 10/11, o filtro de suporte excluiu 975 deles, restando 36.317 elegíveis; no conjunto de 19/11, excluiu 1.135, restando 36.157. A máscara usada nas estatísticas é a ROI exportada; as perdas sísmicas usam máscaras mais restritas, com as margens de convolução e registro. Os labels de treino têm suas próprias máscaras.

As médias usadas para calcular os desvios não são subtraídas do erro na função de custo: a operação é $(\widehat y-y)/a$. A centralização das entradas sísmicas é uma etapa distinta. Em MSE, o código eleva esse resíduo normalizado ao quadrado, de modo que o efeito da escala é $a^2$ no denominador.

Fontes: [fit_normalization em data.py](../src/seismic_inversion/fourd/data.py), [ordem da preparação em engine.py](../src/seismic_inversion/fourd/engine.py), [termos supervisionados em losses.py](../src/seismic_inversion/fourd/losses.py), [termos físicos em registration.py](../src/seismic_inversion/fourd/registration.py), [manifesto com os valores](../runs/unisim_4d_native_synthetic_20261110_160626/training/manifest.json) e [configuração congelada](../runs/unisim_4d_native_synthetic_20261110_160626/requested_config.yaml).

**7. Treinamento, balanceamento e seleção do modelo**

O treinamento utiliza Adam e o balanceador ReLoBRaLo, que adapta coeficientes a partir da evolução relativa das perdas de treino.

Os coeficientes iniciais, em ordem L1–L9, são:

$$
\boldsymbol\lambda^{(0)}=(1,1,1,1,0{,}01,1,1,1,0{,}1).
$$

O ReLoBRaLo adapta os coeficientes com base na evolução relativa das perdas de treino. Nesta configuração, cada coeficiente permanece entre 0,25 e 4 vezes o inicial, e a soma é mantida em 7,11. Os coeficientes não representam percentuais de importância científica: a contribuição também depende do valor de cada termo e de seus gradientes. Ter $\lambda_6=1$ e $\lambda_1=1$, por exemplo, não lhes atribui necessariamente a mesma influência.

Em cada atualização, L1/L2/L8 usam um batch rotulado e os demais termos usam um batch sísmico; ambos compartilham a mesma wavelet. Os batches configurados são quatro traços rotulados e 32 sísmicos. Cada termo é reduzido separadamente, e o loader rotulado reinicia quando necessário. Isso mantém a distinção entre número de traços, frequência de exposição e peso da loss.

O checkpoint é escolhido por um critério fixo de validação:

$$
\mathcal{V}=L_{1,\mathrm{val}}+L_{2,\mathrm{val}}+L_{8,\mathrm{val}}.
$$

Os pesos adaptativos de treino não entram nesse escore. L3–L7 e L9 influenciam o aprendizado, mas não participam diretamente da seleção atual. Os labels de teste e o shift de referência não entram no treinamento ou na escolha do checkpoint.

As estatísticas de pré-processamento e as referências da wavelet usam somente dados autorizados de treino. Os locais dos poços de validação e teste são excluídos das rotas de treinamento e incluídos na inferência final. Um minibatch é um grupo de traços usado em uma atualização; uma época percorre o conjunto sísmico selecionado. O loader dos poços reinicia quando necessário, de modo que o número de épocas não equivale ao número de exposições dos labels.

O checkpoint é o arquivo com o estado do modelo e as informações necessárias para reutilizá-lo. O selecionado pela validação é salvo como best.ckpt; o último estado é salvo como last.ckpt. A configuração, a normalização, os índices dos dados e as referências da wavelet são preservados. A preparação e a aplicação das perdas estão em [engine.py](../src/seismic_inversion/fourd/engine.py); o balanceamento está em [balancing.py](../src/seismic_inversion/fourd/balancing.py).

**Imagens do melhor modelo até cada época.** A implementação de 19/11/2026 acrescenta a seção `best_model` ao W&B. Para uma época observada $e$, o checkpoint mostrado é aquele com o menor escore fixo de validação entre as épocas já concluídas:

$$
b(e)=\operatorname*{arg\,min}_{1\leq j\leq e}\mathcal{V}_j.
$$

Em caso de empate, permanece a primeira época que atingiu o mínimo. A época observada é registrada em `best_model_observed_epoch`; a época selecionada, em `best_model/checkpoint_epoch`, também aparece nas legendas; o escore correspondente fica em `best_model/validation_loss`. Assim, a imagem da época observada 10 pode representar o checkpoint da época 5. Isso indica ausência de melhora na validação entre essas épocas, sem alterar o estado do treinamento.

O conjunto de imagens inclui Vp base/monitor, ΔVp e S, comparação δt/S, sísmicas observadas/reconstruídas, wavelet, um poço de treino e o alinhamento no fluxo nativo. A seção espacial continua em Y=7517385, com eixo X–TWT. Quando um novo mínimo é alcançado, as imagens desse modelo são calculadas ou reaproveitadas da figura corrente da mesma época; nas épocas seguintes, a mídia é reutilizada até a próxima melhora. A série `images/*` mantém o diagnóstico do modelo corrente no intervalo configurado. Nenhum label de teste ou shift de referência é consultado para produzir ou selecionar essas imagens. A implementação está em [tracking.py](../src/seismic_inversion/fourd/tracking.py) e [best_tracking.py](../src/seismic_inversion/fourd/best_tracking.py).

O treino regional de 19/11 já estava em execução quando essa funcionalidade foi adicionada, permanecendo com o código de logging carregado no início. Para preservar a execução, o [utilitário de recuperação](../scripts/backfill-best-model-4d.py) coletou o histórico e as imagens disponíveis localmente; um processo separado aguardou o status final `complete`, gravado após o fechamento do W&B pelo launcher, antes de acrescentar a série ao mesmo run com `resume='must'`. Os passos e métricas originais não foram reescritos; a série recuperada usa seu próprio eixo de época observada. O envio foi **concluído em 19/11 às 12:29:05**, com **53 registros correspondentes às épocas 1 e 5–56**, e os checkpoints históricos das épocas 1 e 5, conforme o melhor estado disponível em cada momento. Os melhores estados das épocas 2–4 já haviam sido sobrescritos, sem imagens correspondentes; essas três épocas ficaram declaradas indisponíveis, sem substituição por um modelo futuro.

Os **54 testes do fluxo 4D passaram em 19/11/2026**, incluindo quatro novos testes da seleção por mínimo acumulado, reutilização de mídia, execução real do SDK W&B em modo offline sem leitura de labels de teste e bloqueio do envio enquanto o treino não está concluído. O teste offline também verifica preservação do estado de treinamento do modelo e do gerador aleatório durante a geração das figuras. Essa evidência verifica o logging, sem acrescentar evidência de precisão geofísica. [Log dos testes](../runs/unisim_4d_native_synthetic_20261119_112537/best_model_tests.log), [histórico preservado](../runs/unisim_4d_native_synthetic_20261119_112537/best_model_history/history.json) e [status final do envio](../runs/unisim_4d_native_synthetic_20261119_112537/best_model_history/upload_status.json).

O orçamento de 60 minutos limita o loop de treinamento. Preparação, validação, teste, inferência e escrita adicionam tempo. As operações de deposição com scatter_add em CUDA podem ser não determinísticas mesmo com semente fixa.

**8. Experimentos e resultados registrados**

O export UNISIM usado no experimento de **10/11/2026** contém **37.298 traços**, 158 amostras de 1959 a 2273 ms, dt=2 ms. Há 14 poços de treino, três de validação e três de teste. Após excluir locais reservados e traços sem suporte temporal suficiente, 36.317 traços ficaram elegíveis para treinamento. Esses resultados não demonstram transferência para outro levantamento ou desempenho em dados de campo.

O treino regional `unisim_4d_native_synthetic_20261110_160626` foi **concluído em 10/11/2026 às 17:09:42**, horário de São Paulo, com base sintética e ReLoBRaLo. O loop utilizou 60 minutos, 63.553 atualizações e chegou à época 56, parcial. Preparação, avaliações e inferência elevaram o tempo total para aproximadamente 63 minutos. O checkpoint selecionado é da **época 3**. [Status](../runs/unisim_4d_native_synthetic_20261110_160626/status.json) e [histórico](../runs/unisim_4d_native_synthetic_20261110_160626/training/metrics.csv).

O erro absoluto médio (MAE) mede a magnitude média do erro. A raiz do erro quadrático médio (RMSE) dá maior influência aos erros grandes. O coeficiente de determinação R² compara a soma dos erros quadráticos com a variabilidade dos alvos em torno de sua média.

| Propriedade no teste final | MAE (m/s) | RMSE (m/s) | R² amostral |
| --- | ---: | ---: | ---: |
| Vp base | 263,3 | 365,9 | 0,654 |
| Vp monitora | 261,4 | 356,3 | 0,631 |
| ΔVp | 41,8 | 55,4 | 0,236 |

Essas métricas usam **111 amostras temporais válidas por propriedade nos três poços de teste**; não são 111 poços ou observações espacialmente independentes. O R² é calculado sobre as amostras válidas agrupadas. O ΔVp apresenta menor R² que as velocidades individuais: seu erro absoluto menor não significa recuperação proporcionalmente melhor. [Métricas originais](../runs/unisim_4d_native_synthetic_20261110_160626/training/test_metrics.json).

O erro de treino continuou diminuindo, mas o escore de validação foi de 1,8114 na época selecionada para 2,1711 na última. Esse comportamento é compatível com sobreajuste aos poços de treino e merece investigação; prolongar o treino não melhorou o critério de seleção nesta execução.

A inferência cobriu todos os traços e gerou **14 SEG-Y registrados como verificados por leitura**, incluindo S acumulado e monitora observada alinhada à base. O MAE sísmico regional foi 0,196 na base e 0,232 na monitora, nas unidades de amplitude do export. As máscaras permitiram avaliar cerca de **19,4% e 20,9% de todas as amostras exportadas**, respectivamente, devido às margens de suporte da wavelet e do registro. Esses percentuais não são frações da ROI nem significam exclusão do restante da inferência. [Reconstrução e cobertura](../runs/unisim_4d_native_synthetic_20261110_160626/prediction/metrics.json) e [manifesto SEG-Y](../runs/unisim_4d_native_synthetic_20261110_160626/prediction/segy/manifest.json).

**Triagem do ramo auxiliar.** Seis pilotos compararam ausência de auxiliar, base observada e base sintética, usando duas sementes, 1.024 traços e 768 atualizações por execução. A base sintética obteve o menor escore médio de validação: **2,0388**, contra 2,0946 sem auxiliar e 2,0903 com base observada. Foi a opção selecionada nessa triagem; duas sementes não estabelecem superioridade estatística. A referência de shift e os labels de teste não participaram da escolha. [Evidência dos pilotos](execucao-registro-aprendido-20261110.md).

O manifesto dos [produtos SEG-Y](../runs/unisim_4d_native_synthetic_20261110_160626/prediction/segy/manifest.json) identifica a coordenada e as máscaras de cada volume. O arquivo time_shift_ms.sgy contém S acumulado, enquanto δt intervalar permanece nos arrays NumPy e nos gráficos. Zeros fora das máscaras são placeholders, não valores físicos validados.

**Reexportação e novo treinamento em 19/11/2026.** O pesquisador forneceu `viewer_4d_20261119_101157_148392` para substituir o recorte anterior. O novo export mantém 37.298 traços e dt=2 ms, com **153 amostras entre 1969 e 2273 ms**. O contexto dentro dessa janela foi preservado (`temporal_filter: false`); o pareamento espacial e as divisões dos mesmos 20 poços foram verificados. Permanecem 14 poços de treino, três de validação e três de teste. O filtro fixo de suporte da wavelet e do registro deixou **36.157 traços elegíveis**.

A preparação executou um treino curto de duas épocas em CUDA com o conjunto real, limitado a 64 traços sísmicos e com teste final desabilitado. A verificação confirmou os nove termos, atualização do ReLoBRaLo, positividade dos Vp e dos intervalos temporais, soma contínua de δt e geração das seis figuras com 245 traços em Y=7517385. Esse procedimento verifica compatibilidade e funcionamento, sem medir a precisão da inversão. O código numérico coincide com o da execução regional anterior. [Preparação e evidências](../runs/newexport_preparation_20261119/preflight.json).

O treino regional `unisim_4d_native_synthetic_20261119_112537` foi **iniciado em 19/11/2026 às 11:25:39**, horário de São Paulo, do zero, com semente 31, base sintética no ramo auxiliar, ReLoBRaLo e limite de 60 minutos. A nova configuração altera apenas o caminho do conjunto em relação ao protocolo anterior; o tamanho temporal e as máscaras são derivados do novo export. A seleção permanece pelo escore fixo de Vp/ΔVp na validação. Não há referência de shift no treino/seleção; o teste fica para a avaliação final do checkpoint selecionado.

O treino e seu pós-processamento foram **concluídos em 19/11/2026 às 12:28:47**, horário de São Paulo. O histórico registra 62.994 atualizações e chega à época 56, parcial; o checkpoint selecionado pela validação é o da época 5. O launcher realizou inferência dos 37.298 traços e exportação dos 14 SEG-Y, registrados no manifesto como verificados. A cobertura sísmica regional é de 18,83% na base e 19,17% na monitora, em relação a todas as amostras exportadas de cada levantamento; a investigação das margens na seção 4 explica por que esses números diferem da cobertura da ROI. Os dados e resultados de 10/11 foram preservados. Como a janela e a população com suporte válido mudaram, uma comparação deve declarar essas diferenças de cobertura. [Status final](../runs/unisim_4d_native_synthetic_20261119_112537/status.json), [configuração congelada](../runs/unisim_4d_native_synthetic_20261119_112537/requested_config.yaml), [log](../runs/unisim_4d_native_synthetic_20261119_112537/execution.log), [produtos SEG-Y](../runs/unisim_4d_native_synthetic_20261119_112537/prediction/segy/manifest.json) e [W&B](https://wandb.ai/anthony-bet-universidade-federal-de-santa-catarina/4d-pinn-seismic-inversion/runs/pzoz6ufk).

**Treinamento regional com padding, iniciado em 19/11/2026 às 15:45:18.** A execução `unisim_4d_zero_padding_20261119_154516` usa o export `viewer_4d_20261119_131929_551660`, com 37.298 traços e 169 amostras entre 1937 e 2273 ms, dt=2 ms. Foi iniciada do zero em CUDA, na GTX 1080 Ti, com semente 31 e orçamento de 60 minutos para o loop. O modelo recebe padding interno de 58 amostras/116 ms por lado, mantendo os tempos e tamanhos originais nas saídas. Os 37.292 traços autorizados são elegíveis, sem limite de traços; os locais dos três poços de validação e três de teste ficam excluídos de todas as rotas de treino. A supervisão usa os mesmos 14 poços de treino, e a wavelet usa oito referências sísmicas fixas de treino.

O protocolo manteve nove perdas com MAE, ramo auxiliar de base sintética e ReLoBRaLo, com pesos iniciais `[1,1,1,1,0.01,1,1,1,0.1]`. A seleção usou o critério fixo de Vp/ΔVp na validação; os labels de teste foram avaliados somente ao final, no checkpoint selecionado. O W&B registrou o run `mnai4z3u`, com a seção Y=7517385 e séries do modelo corrente e do melhor modelo disponível até cada época. O launcher realizou a inferência dos 37.298 traços e a exportação/verificação dos 15 SEG-Y após o treinamento, preservando a janela completa e a máscara ROI separada.

A preparação confirmou que os seis arquivos de código numérico/logging/exportação coincidem por SHA-256 com a implementação verificada pelos 59 testes 4D e pelo treino curto CUDA. O manifesto e os arquivos de máscara/horizontes do conjunto coincidiram com a auditoria anterior. A execução e seu pós-processamento foram **concluídos em 19/11/2026 às 16:48:41**, com **62.086 atualizações**, chegando à época 54, parcial. A validação selecionou o checkpoint da **época 2**, com escore fixo **2,13400**. A inferência cobriu os 37.298 traços e todos os 15 SEG-Y foram registrados como verificados. O `section.json` confirma 245 traços em Y=7517385, janela original com 169 amostras e padding interno de 58 pontos por lado. Os MAE finais de teste foram **299,15 m/s para Vp base, 287,19 m/s para Vp monitora e 47,23 m/s para ΔVp**, nos mesmos 111 pontos válidos por propriedade dos três poços reservados. O R² amostral de ΔVp foi **−0,0655**, indicando desempenho inferior à predição constante pela média dos alvos nesse critério. A reconstrução da diferença sísmica teve MAE **0,04953 na janela completa** e **0,16956 no suporte comum da ROI**; as populações são diferentes e seus números não são intercambiáveis. Essa execução é a referência para a ablação descrita a seguir. [Configuração congelada](../runs/unisim_4d_zero_padding_20261119_154516/requested_config.yaml), [preflight](../runs/unisim_4d_zero_padding_20261119_154516/preflight.json), [status](../runs/unisim_4d_zero_padding_20261119_154516/status.json), [teste final](../runs/unisim_4d_zero_padding_20261119_154516/training/test_metrics.json), [reconstrução](../runs/unisim_4d_zero_padding_20261119_154516/prediction/metrics.json) e [W&B](https://wandb.ai/anthony-bet-universidade-federal-de-santa-catarina/4d-pinn-seismic-inversion/runs/mnai4z3u).

**Ablação de L7 em 23/11/2026.** Foi realizado um treino completo sem L7, comparado ao experimento mais recente com padding. A retirada de L7 não melhorou os resultados globais e piorou principalmente o contraste sísmico e o time shift; L7 foi mantida na configuração padrão. O protocolo, as métricas, as figuras e as limitações estão no [relatório específico do experimento](experimento-ablacao-l7-20261123.md).

**9. Limitações e rastreabilidade**

O fluxo completo de treinamento e inferência foi executado, com avaliação final de Vp/ΔVp em poços reservados. O registro da implementação de 10/11/2026 documenta **83 testes aprovados** e um treinamento curto de verificação em GPU CUDA, de duas épocas, com recarga e inferência. Essa evidência sustenta o funcionamento do software, sem estabelecer precisão geofísica. [Registro dos testes](../runs/registration_v2_implementation_20261110/checks.json).

A consistência interna das previsões precisa ser distinguida de seu acerto físico. Na execução de 10/11, o S previsto variou aproximadamente de −3,006 a +0,550 ms na população resumida, e o MAE do resíduo físico foi 0,00628, adimensional. **Nenhum desses números mede erro contra o shift verdadeiro.** A avaliação apresentada não estabelece precisão do registro nem da wavelet. Uma boa reconstrução também pode coexistir com ambiguidades entre velocidade, wavelet e alinhamento.

Os pontos que mais condicionam a interpretação são a recuperação ainda limitada de ΔVp no teste, a escolha precoce do melhor checkpoint, a pequena população de poços reservados, a cobertura sísmica válida e as hipóteses de Gardner, wavelet comum e deformação desprezível. Comparações controladas e avaliações independentes são necessárias para atribuir benefícios a cada componente.

A [configuração congelada](../runs/unisim_4d_native_synthetic_20261110_160626/requested_config.yaml), o [manifesto de treinamento](../runs/unisim_4d_native_synthetic_20261110_160626/training/manifest.json), o [log](../runs/unisim_4d_native_synthetic_20261110_160626/execution.log) e a [cópia do código executado](../runs/unisim_4d_native_synthetic_20261110_160626/source_snapshot/) permitem rastrear a execução. Os registros identificam semente 31, Python 3.11.9, PyTorch 2.3.1 e GPU GTX 1080 Ti. Esses metadados descrevem o experimento registrado; os resultados não são afirmações de desempenho em outro conjunto.
