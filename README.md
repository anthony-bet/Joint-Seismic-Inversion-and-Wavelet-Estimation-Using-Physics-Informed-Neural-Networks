# Inversão sísmica 4D com registro aprendido

O fluxo atual recebe **sísmica base e monitora original**, sem alinhamento
prévio dos eventos e sem canal de diferença. A rede estima **Vp_base, ΔVp,
δt intervalar e uma wavelet compartilhada**. Vp_produtor é calculado como
`Vp_base + ΔVp`; as duas velocidades e os labels estão no **tempo da base**.
O mapa aprendido leva os eventos para o tempo original da monitora.

Use [unisim_train_4d_padded_20261119.yaml](configs/unisim_train_4d_padded_20261119.yaml)
para o export `viewer_4d_20261119_131929_551660` (169 amostras, 1937–2273 ms),
com padding interno e avaliação da janela completa. A configuração da
[execução anterior de 19/11](configs/unisim_train_4d_registered_20261119.yaml)
permanece preservada. O template é
[unisim_train_4d.yaml](configs/unisim_train_4d.yaml). Decisões:
[plano aprovado](docs/plano-inversao-4d-sem-registro-previo.md).
Os [resultados da execução e dos seis pilotos](docs/execucao-registro-aprendido-20261110.md)
registram a seleção do ramo auxiliar com base sintética e seus limites.
O [treino regional de uma hora iniciado após essa seleção](docs/treino-regional-registro-20261110.md)
usa todos os traços elegíveis e ReLoBRaLo; consulte seu status antes de assumir conclusão.
O código está em [fourd/](src/seismic_inversion/fourd/).
O [relatório de acompanhamento](docs/relatorio-acompanhamento.md) apresenta a
visão geral, os operadores físicos, a função de custo e os resultados verificados.
O treino regional com padding foi concluído em 19/11 às 16:48, após uma hora
de treino, inferência e exportação dos 15 SEG-Y verificados. Consulte o
[status](runs/unisim_4d_zero_padding_20261119_154516/status.json) e o
[W&B](https://wandb.ai/anthony-bet-universidade-federal-de-santa-catarina/4d-pinn-seismic-inversion/runs/mnai4z3u).
O treino anterior de 19/11 está registrado na seção de experimentos do relatório.

A retirada de L7 foi testada em 23/11 e não melhorou os resultados globais.
L7 permanece ativa na configuração padrão. O protocolo, os resultados e as
limitações estão no [relatório específico do experimento](docs/experimento-ablacao-l7-20261123.md).
Experimentos anteriores e seus arquivos foram preservados; configurações antigas
sem `data.event_registration: learned` usam o fluxo histórico de três canais.

## Dados, unidades e formas

`B` = traços no batch; `T` = amostras; `R` = referências fixas da wavelet;
`K` = amostras da wavelet, ímpar. Tensores float32 têm eixos
`[traço, canal, tempo]`; máscaras são booleanas. Vp/ΔVp estão em **m/s**;
tempo, δt e S em **ms TWT**; XY mantém as unidades do SEG-Y.

| Quantidade | Forma | Coordenada / significado |
| --- | --- | --- |
| `input` | `[B,2,T]` | Base e monitora original, na grade comum de tempos absolutos. |
| `reference` | `[R,2,T]` | Referências fixas exclusivamente de treino. |
| `vp_base`, `delta_vp`, `vp_monitor` | `[B,1,T]` | Todas no tempo da base; `vp_monitor = vp_base + delta_vp`. |
| `time_shift_interval_ms` | `[B,1,T]` | δt entre amostras vizinhas; último valor é placeholder zero. |
| `time_shift_ms` | `[B,1,T]` | S acumulado, definido no tempo da base. |
| `wavelet` | `[1,1,K]` | Compartilhada, estimada pela cabeça espectral. |
| Sísmica base estimada | `[B,1,T]` | Tempo da base. |
| Sísmica produtora estimada | `[B,1,T]` | Tempo original da monitora. |
| Monitora real alinhada | `[B,1,T]` | Monitora observada reamostrada no tempo da base. |

As entradas são `[(s_base-μ_s)/σ_s, (s_monitor-μ_s)/σ_s]`. Média e desvio
comuns usam somente traços/amostras autorizados de treino. Não se normaliza cada
traço separadamente; os alvos sísmicos preservam suas amplitudes físicas.

Configuração explícita obrigatória:

```yaml
data:
  event_registration: learned
  label_time_coordinate: baseline
model:
  parameterization: base_delta
```

Pareamento XY e grade TWT comum não significam alinhamento de eventos.
O viewer recorta tempos absolutos comuns e não desloca eventos; seu YAML novo
deixa a coordenada dos labels como `unspecified`, para declaração pelo pesquisador.
Para este UNISIM, o pesquisador confirmou ambos os Vp no tempo da base.
O campo histórico `registered: true` não deve ser usado no novo fluxo.

## Modelo e mapa temporal

O encoder mantém CNNs com dilatações 1/3/6 e três GRUs bidirecionais, sem dropout
nem estatísticas de batch. A cabeça de propriedades produz dois valores brutos:
um Vp_base positivo por softplus e um contraste com sinal
`ΔVp = Vp_base * limite_Δ * tanh(raw_Δ)`.
O limite inicial é 0,5: Vp_produtor permanece positivo.

A cabeça independente de δt produz incrementos limitados inicialmente a
±0,25 da amostragem. Eles são integrados em float64 e o campo acumulado passa
por `max_shift_ms * tanh(S_bruto/max_shift_ms)`. Os deltas efetivos são as
diferenças desse campo limitado; são reintegrados para construir S. Isso mantém
o mapa estritamente crescente. O limite inicial **12 ms é uma escolha numérica
configurável**, não foi ajustado pela referência de time shift.

Acima da primeira amostra da ROI de cada traço, ΔVp e δt são fixados em zero,
conforme a informação do pesquisador de ausência de mudanças acima da zona.
A soma percorre todo o contexto e **não reinicia ao cruzar máscaras da ROI**:

```text
S[0] = 0
S[k] = soma(delta_t[0:k])
t_monitor[k] = t_base[k] + S[k]
```

Em UNISIM, os relógios começam em 1959 ms; o shift inicial continua sendo zero.
Essa âncora é uma hipótese deste conjunto, não uma condição universal. Não há
uma saída adicional S0. Lacunas reais de contexto são rejeitadas explicitamente;
o export precisa preservar as amostras fora da ROI (`temporal_filter: false`).

A wavelet mantém a cabeça espectral condicionada às referências fixas de treino,
suavização gaussiana de cinco bins, fase constante aprendida, DC zero e
`irFFT + fftshift`. Não depende da composição do batch principal nem tem amplitude
normalizada. Com 0,2 s e 2 ms, K=101.

## Operadores físicos e alinhamento

Gardner fornece o coeficiente 5/8, aceito pelo pesquisador sem dados de densidade:

```text
r_i[k] = (5/8) * (Vp_i[k+1]-Vp_i[k]) / Vp_i[k]
base_estimada = convolução(wavelet, r_base)
monitor_estimada = convolução(wavelet, transportar_interfaces(r_produtor, S))
r_físico = (Vp_produtor/Vp_base) * (1 + delta_t/dt) - 1
```

As interfaces ficam na amostra superior; a última interface é desconhecida.
O transporte deposita cada amplitude entre os dois tempos nativos vizinhos:
conserva a soma das amplitudes das interfaces interiores, sem normalizá-las pelo
stretch. A wavelet é aplicada **depois**, uma única vez. A deposição linear é uma
aproximação discreta; fracionamentos subamostrais podem suavizar eventos.
Acumulações `scatter_add` em CUDA podem ser não determinísticas.

O resíduo por produto implementa a combinação das Eqs. (4)–(5) do
[artigo EAGE](papers/EAGE_SeismicInversion_BLI4D.pdf), PDF p. 2, sob intervalos
de profundidade aproximadamente constantes. Não usa ln nem shift de referência.
Aumento de Vp corresponde a δt negativo; compactação desconhecida não está modelada.

O ramo auxiliar usa `W(base_real, S)` ou `W(base_sintética, S)`, com mapa inverso
diferenciável e correlação local normalizada com sinal. Esse warping de waveform
pode esticar a wavelet e é apenas um critério auxiliar de alinhamento, não o
operador de amplitudes do ramo produtor. `auxiliary_source: off` exige peso L9=0.
A monitora alinhada para visualização é `s_monitor(t_base + S(t_base))`.

## Losses e seleção

Todas as médias usam somente suas amostras válidas. MAE/MSE é configurável;
o cosseno pequeno das reconstruções tem peso inicial 0,01.

| Termo | Objetivo |
| --- | --- |
| L1 | Vp_base contra Vp2013, na base, dividido pela escala Vp de treino. |
| L2 | Vp_base + ΔVp contra Vp2024, também na base. |
| L3 | Reconstrução sísmica base, escala comum σ_s, mais cosseno. |
| L4 | Reconstrução sísmica monitora em tempo nativo, escala σ_s, mais cosseno. |
| L5 | Frequência espectral normalizada média da wavelet. |
| L6 | MAE/MSE de r_físico, adimensional, na ROI; última amostra excluída. |
| L7 | Reconstrução da diferença monitor-base em tempos de aquisição, escala própria de treino. |
| L8 | ΔVp contra Vp2024−Vp2013 nos labels pareados da base; escala em m/s de treino, piso inicial 5 m/s. |
| L9 | 1−correlação local com sinal entre base deformada e monitora; janela inicial de 9 amostras. |

Pesos iniciais L1–L9: `[1,1,1,1,0.01,1,1,1,0.1]`. São prioridades iniciais,
não resultados de tuning. Adam, weight decay e clipping permanecem configuráveis.

A validação usa **L1_val + L2_val + L8_val** com pesos fixos e escalas de treino,
mesmo com balanceamento automático. ReLoBRaLo/DWA/fixed continuam configuráveis;
os pilotos de escolha do ramo auxiliar usam pesos fixos para controlar a comparação.
W&B/CSV guardam perdas brutas, `loss_fixed`, pesos e contribuições efetivas.
O teste é avaliado apenas ao final quando habilitado; pilotos o desabilitam.

Com `registration.boundary_mode: zero_padding`, a rede recebe contexto externo
de amplitude física zero. A refletividade também é estendida por zeros; o
transporte da monitora e a convolução ocorrem antes de remover esse padding.
Para a wavelet de 200 ms, dt=2 ms e limite de S=12 ms, são **58 amostras (116 ms)
de cada lado**. Os zeros são internos: não entram nas estatísticas, labels ou
métricas como observações e não alteram o eixo temporal dos produtos.

As perdas sísmicas mantêm a ROI, sem a erosão das bordas no novo modo; a monitora
mantém a dilatação da zona para o transporte temporal. Inferência, gráficos e
avaliação sísmica final cobrem **toda a janela original do viewer**, com métricas
adicionais na ROI. A validação/teste de Vp continua usando somente labels válidos.
O padding assume sinal/refletividade nulos fora da janela; não recupera o dado
externo nem garante ausência de artefatos nas extremidades.

Configurações sem essa opção conservam `boundary_mode: valid`, com exclusão das
margens históricas. Checkpoints antigos continuam usando sua política original.

## Execução, logs e exportação

Use o ambiente Conda `torch` e **PYTHONPATH deste workspace**: o editable antigo
aponta para outro projeto.

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
conda run -n torch python -m seismic_inversion.fourd train --config configs/unisim_train_4d_padded_20261119.yaml --output runs/NOVO_TREINO --device cuda
conda run -n torch python -m seismic_inversion.fourd infer --checkpoint runs/NOVO_TREINO/best.ckpt --output runs/NOVA_INFERENCIA --device cuda
```

O launcher `scripts/train-and-infer-4d.py` combina as duas etapas com status e
cópia do código. Nenhum diretório existente é sobrescrito. Poços de validação/teste
são excluídos de todas as rotas de treino, inclusive referências de wavelet;
a inferência inclui todos os traços.

No viewer, a exportação preserva as amplitudes originais de base e monitora em
toda a faixa temporal escolhida. A máscara ROI continua separada, entre os
horizontes de cada traço. **Mostrar apenas zona entre horizontes (prévia)**
afeta somente os gráficos, mantendo o contexto sísmico nos arrays e SEG-Y.

W&B registra métricas, pesos e figuras de Vp/ΔVp/S, δt/S, sísmicas nativas,
wavelet, poço de treino e monitora real alinhada à base. A seção é **Y=7517385**,
X–TWT, sem conversão a profundidade. Figuras por época não consultam labels de teste.

A seção **`best_model`** registra, em cada época, as imagens do melhor checkpoint
de validação disponível até aquele momento: Vp/ΔVp/S, δt/S, sísmicas, wavelet,
poço de treino e alinhamento. `best_model_observed_epoch` identifica a época
observada; `best_model/checkpoint_epoch` e a legenda identificam a época do
modelo selecionado. As imagens permanecem iguais enquanto não houver melhora
na validação e são recalculadas somente quando o melhor modelo muda. A série
`images/*` continua mostrando o modelo corrente no intervalo configurado.

Para uma execução iniciada antes dessa implementação, o utilitário
`scripts/backfill-best-model-4d.py` preserva o histórico local e acrescenta as
imagens ao mesmo run somente após seu encerramento, sem reescrever os passos
originais. Épocas sem checkpoint ou imagens preservados ficam declaradas como
indisponíveis; o melhor modelo final nunca substitui retroativamente esses estados.

Inferência salva arrays, coordenadas declaradas, máscaras, métricas e 15 SEG-Y no modo com padding:
Vp_base, Vp_produtor, ΔVp, **S acumulado**, reconstruções base/monitor/diferença,
monitora real alinhada, seis máscaras de validade e `inversion_roi_mask.sgy`.
No modo com padding, `inversion_valid_mask.sgy` indica a janela completa;
`inversion_roi_mask.sgy` preserva separadamente a zona entre horizontes.
`seismic_valid_mask.npy` indica a janela avaliada e `seismic_roi_valid_mask.npy`
guarda o suporte usado no treino (zona dilatada na monitora).
O modo histórico conserva seus 14 produtos. δt permanece no NumPy e
nos gráficos; o SEG-Y de shift é `time_shift_ms.sgy`. Cabeçalhos/geometria vêm
da base, com o eixo TWT comum e coordenada temporal de cada produto no manifesto.
Zeros fora da validade são placeholders. Cada SEG-Y passa por leitura de verificação.

## Depuração e limites

- **Reconstrução boa e Vp/shift ruins:** consistência entre previsões não fornece
  observação independente; confira labels, L8, L6 e validação. O problema conjunto
  Vp/wavelet/registro continua sujeito a ambiguidades.
- **Shift no limite:** acompanhe `shift_cap_fraction`; revise contexto e limite
  sem escolher parâmetros pela referência de shift.
- **Poucos traços/amostras válidos:** confira duração da wavelet, janela exportada
  e margens fixas. Não mascare as saídas dinamicamente para reduzir o erro.
- **Polaridade/fase:** convolução inverte o kernel antes de conv1d; NCC usa sinal.
- **Contagens de labels ou escalas:** confira splits de poços completos e
  `manifest.json`. Todas as estatísticas vêm do treino.
- Testes numéricos e smokes demonstram funcionamento do software, não precisão
  geofísica nem superioridade do método.

Referências: o artigo EAGE fundamenta relações físicas; Alfarraj e AlRegib (2019)
fundamentam a motivação CNN-GRU/semissupervisão; a dissertação fundamenta a cabeça
de wavelet e sua regularização. Registro aprendido e ΔVp direto são adaptações
deste projeto. O [guia anterior](docs/inversao-4d.md) contém histórico; para o novo
fluxo, prevalecem este README e o plano aprovado.
