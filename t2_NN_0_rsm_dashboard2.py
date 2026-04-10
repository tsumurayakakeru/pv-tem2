import streamlit as st
import plotly.graph_objects as go
import numpy as np
import math
import csv

class t2_NN_0:
    def __init__(self):
        self.n_input = 2
        try:
            with open('t2_NN_0.csv', encoding='utf-8-sig', errors='ignore') as csvfile:
                filereader = csv.reader(csvfile)
                next(filereader); next(filereader)
                self.x_range = [[0.0, 0.0] for _ in range(2)]
                for i in range(2):
                    self.x_range[i] = [float(value) for value in next(filereader)]
                next(filereader)
                self.y_range = [float(next(filereader)[0]) for _ in range(2)]
                next(filereader)
                self.out_range = [float(next(filereader)[0]) for _ in range(2)]
                next(filereader)
                self.w1 = [[float(v) for v in next(filereader)] for _ in range(13)]
                next(filereader)
                self.b1 = [float(next(filereader)[0]) for _ in range(13)]
                next(filereader)
                self.w2 = [[float(v) for v in next(filereader)] for _ in range(1)]
                next(filereader)
                self.b2 = [float(next(filereader)[0]) for _ in range(1)]
        except Exception as e:
            raise Exception(f"CSVデータ不整合: {e}")

    def evaluate(self, x):
        if len(x) != 5: return math.nan
        xx = [x[1], x[3]] # R2 と R4
        xn = [0.0, 0.0]
        for i in range(2):
            xn[i] = (2 * xx[i] - self.x_range[i][0] - self.x_range[i][1]) / (self.x_range[i][1] - self.x_range[i][0])
        n1 = [self.b1[i] + sum(self.w1[i][j] * xn[j] for j in range(2)) for i in range(13)]
        y1 = []
        for val in n1:
            try:
                ex = math.exp(-2.0 * val)
                y1.append((1.0 - ex)/(1.0 + ex))
            except:
                y1.append(-1.0 if val > 0 else 1.0)
        yn = self.b2[0] + sum(self.w2[0][j] * y1[j] for j in range(13))
        y = self.y_range[0] + (self.y_range[1] - self.y_range[0])/(self.out_range[1] - self.out_range[0]) * (yn - self.out_range[0])
        return y

def main():
    st.set_page_config(layout="wide")
    st.title("📊 RSM Dashboard")

    try:
        model = t2_NN_0()
    except Exception as e:
        st.error(f"モデル読み込み失敗: {e}")
        return

    # サイドバー（範囲を固定）
    st.sidebar.header("Parameters")
    r1 = st.sidebar.number_input("R1", value=0.04)
    r2 = st.sidebar.slider("R2 (Active)", 0.2, 0.7, 0.45) # 0.2~0.7
    r3 = st.sidebar.number_input("R3", value=0.03)
    r4 = st.sidebar.slider("R4 (Active)", 1.0, 10.0, 5.0) # 1.0~10.0
    r5 = st.sidebar.number_input("R5", value=0.11)

    # 予測計算と結果表示
    t2_val = model.evaluate([r1, r2, r3, r4, r5])
    st.metric("Predicted t2", f"{t2_val:.4f}")

    # 3D曲面描画
    res = 20
    r2_line = np.linspace(0.2, 0.7, res)
    r4_line = np.linspace(1.0, 10.0, res)
    Z = np.zeros((res, res))
    for i in range(res):
        for j in range(res):
            Z[i, j] = model.evaluate([r1, r2_line[j], r3, r4_line[i], r5])

    fig = go.Figure(data=[go.Surface(z=Z, x=r2_line, y=r4_line, colorscale='Viridis')])
    fig.update_layout(scene=dict(xaxis_title='R2', yaxis_title='R4', zaxis_title='t2'), height=600)
    st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()
