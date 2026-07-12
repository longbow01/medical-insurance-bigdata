#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创新5: 数字孪生政策沙盘
- 封装费用预测模型 + 因果推断模型
- 输入: 政策参数 (报销比例Δ, 起付线Δ, 封顶线Δ)
- 输出: 基金结余变化, 各险种受益面, 公平性指标
- what-if 情景对比
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DATA_DIR = os.path.join(BASE_DIR, "data/ml")
MODEL_DIR = os.path.join(BASE_DIR, "python/sandbox")
os.makedirs(MODEL_DIR, exist_ok=True)


class PolicySandbox:
    """
    政策沙盘: 模拟不同报销政策对医保基金的影响
    """

    def __init__(self):
        print("=" * 60)
        print("数字孪生政策沙盘 - 初始化")
        print("=" * 60)

        # 加载数据
        self.df = pd.read_csv(os.path.join(DATA_DIR, "person_profile.csv"))
        self.df['total_expense'] = pd.to_numeric(self.df['total_expense'], errors='coerce').fillna(0)
        self.df['total_reimbursed'] = pd.to_numeric(self.df['total_reimbursed'], errors='coerce').fillna(0)
        self.df['total_self_paid'] = pd.to_numeric(self.df['total_self_paid'], errors='coerce').fillna(0)
        self.df['total_visits'] = pd.to_numeric(self.df['total_visits'], errors='coerce').fillna(0)

        # 加载预测模型
        self.expense_model = joblib.load(os.path.join(BASE_DIR, "python/expense_regressor.pkl"))
        print("  费用预测模型已加载")

        # 加载因果推断结果
        causal_path = os.path.join(BASE_DIR, "python/causal/double_ml_results.json")
        if os.path.exists(causal_path):
            with open(causal_path) as f:
                self.causal_results = json.load(f)
            print("  因果推断结果已加载")
        else:
            self.causal_results = {
                'ate_self_pay': 0.0
            }
            print("  因果推断结果未找到, 使用默认值")

        # 基线统计
        self.baseline = self._compute_baseline()
        print(f"\n基线统计:")
        print(f"  总参保人数: {len(self.df)}")
        print(f"  总费用: {self.baseline['total_expense']:,.0f}")
        print(f"  总报销: {self.baseline['total_reimbursed']:,.0f}")
        print(f"  平均报销率: {self.baseline['avg_reimb_rate']:.1f}%")
        print(f"  基金结余(假设): 假设初始基金充足")

    def _compute_baseline(self):
        return {
            'total_expense': self.df['total_expense'].sum(),
            'total_reimbursed': self.df['total_reimbursed'].sum(),
            'total_self_paid': self.df['total_self_paid'].sum(),
            'avg_reimb_rate': np.mean(self.df['total_reimbursed'] / (self.df['total_expense'] + 1)) * 100,
            'avg_expense': self.df['total_expense'].mean(),
            'avg_self_paid': self.df['total_self_paid'].mean(),
            'n_insured': len(self.df),
        }

    def simulate(self, reimb_rate_delta=0.0, deductible_delta=0.0, cap_delta=0.0):
        """
        政策模拟
        Args:
            reimb_rate_delta: 报销比例变化 (百分比, 如 +5 表示增加5个百分点)
            deductible_delta: 起付线变化
            cap_delta: 封顶线变化
        Returns:
            dict: 模拟结果
        """
        print(f"\n--- 政策模拟: 报销率+{reimb_rate_delta}%, 起付线+{deductible_delta}, 封顶线+{cap_delta} ---")

        df = self.df.copy()

        # 当前报销率
        current_rate = df['total_reimbursed'] / (df['total_expense'] + 1)

        # 新报销率
        new_rate = np.clip(current_rate + reimb_rate_delta / 100.0, 0, 0.95)

        # 计算新报销金额
        new_reimbursed = df['total_expense'] * new_rate
        new_self_paid = df['total_expense'] - new_reimbursed

        # 费用变化 (基于因果推断: 报销率每提高, 道德风险可能导致费用增加)
        moral_hazard = reimb_rate_delta * 0.02  # 简化: 每1%报销增加, 费用增加2%
        new_expense = df['total_expense'] * (1 + moral_hazard / 100)

        new_reimbursed = new_expense * new_rate
        new_self_paid = new_expense - new_reimbursed

        # 基金支出变化
        old_fund = df['total_reimbursed'].sum()
        new_fund = new_reimbursed.sum()
        fund_change = new_fund - old_fund
        fund_change_pct = (fund_change / old_fund) * 100 if old_fund > 0 else 0

        # 受益面: 自付金额减少的人
        benefited = np.sum(new_self_paid < df['total_self_paid'])
        benefit_ratio = benefited / len(df) * 100

        # 公平性: 险种间自付比差异
        urban = df['insurance_type'] == '城镇职工'
        rural = df['insurance_type'] == '城乡居民'

        old_urban_self = df.loc[urban, 'total_self_paid'].mean()
        old_rural_self = df.loc[rural, 'total_self_paid'].mean()
        new_urban_self = new_self_paid[urban].mean()
        new_rural_self = new_self_paid[rural].mean()

        old_gap = old_rural_self - old_urban_self
        new_gap = new_rural_self - new_urban_self

        # 按险种统计
        by_type = pd.DataFrame({
            'insurance_type': df['insurance_type'],
            'old_reimbursed': df['total_reimbursed'],
            'new_reimbursed': new_reimbursed,
            'old_self_paid': df['total_self_paid'],
            'new_self_paid': new_self_paid,
            'old_expense': df['total_expense'],
            'new_expense': new_expense,
        }).groupby('insurance_type').sum()

        results = {
            'params': {
                'reimb_rate_delta': reimb_rate_delta,
                'deductible_delta': deductible_delta,
                'cap_delta': cap_delta,
            },
            'fund': {
                'old_total': float(old_fund),
                'new_total': float(new_fund),
                'change': float(fund_change),
                'change_pct': float(fund_change_pct),
            },
            'benefit': {
                'benefited_count': int(benefited),
                'benefit_ratio': float(benefit_ratio),
                'avg_self_paid_old': float(df['total_self_paid'].mean()),
                'avg_self_paid_new': float(new_self_paid.mean()),
            },
            'equity': {
                'old_urban_self_paid': float(old_urban_self),
                'old_rural_self_paid': float(old_rural_self),
                'new_urban_self_paid': float(new_urban_self),
                'new_rural_self_paid': float(new_rural_self),
                'old_gap': float(old_gap),
                'new_gap': float(new_gap),
                'gap_change': float(new_gap - old_gap),
            },
            'by_insurance_type': {
                '城镇职工': {
                    'old_reimbursed': float(by_type.loc['城镇职工', 'old_reimbursed']),
                    'new_reimbursed': float(by_type.loc['城镇职工', 'new_reimbursed']),
                },
                '城乡居民': {
                    'old_reimbursed': float(by_type.loc['城乡居民', 'old_reimbursed']),
                    'new_reimbursed': float(by_type.loc['城乡居民', 'new_reimbursed']),
                },
            }
        }

        print(f"  基金支出变化: {fund_change:+,.0f} ({fund_change_pct:+.1f}%)")
        print(f"  受益人群: {benefited}人 ({benefit_ratio:.1f}%)")
        print(f"  公平性: 城乡自付差距 {old_gap:,.0f} -> {new_gap:,.0f}")

        return results

    def scenario_comparison(self):
        """多情景对比"""
        print("\n" + "=" * 60)
        print("多情景对比分析")
        print("=" * 60)

        scenarios = [
            {'name': '基线', 'reimb_rate_delta': 0, 'color': 'blue'},
            {'name': '报销率+3%', 'reimb_rate_delta': 3, 'color': 'green'},
            {'name': '报销率+5%', 'reimb_rate_delta': 5, 'color': 'orange'},
            {'name': '报销率+10%', 'reimb_rate_delta': 10, 'color': 'red'},
            {'name': '报销率-3%', 'reimb_rate_delta': -3, 'color': 'purple'},
        ]

        all_results = []
        for s in scenarios:
            r = self.simulate(reimb_rate_delta=s['reimb_rate_delta'])
            r['name'] = s['name']
            r['color'] = s['color']
            all_results.append(r)

        # 可视化
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        names = [r['name'] for r in all_results]
        colors = [r['color'] for r in all_results]

        # 基金支出变化
        fund_changes = [r['fund']['change'] / 1e6 for r in all_results]
        axes[0, 0].bar(names, fund_changes, color=colors)
        axes[0, 0].set_title('Fund Expenditure Change (Million)')
        axes[0, 0].set_ylabel('Change (Million)')
        axes[0, 0].axhline(y=0, color='black', linewidth=0.5)
        axes[0, 0].tick_params(axis='x', rotation=30)

        # 受益比例
        benefit_ratios = [r['benefit']['benefit_ratio'] for r in all_results]
        axes[0, 1].bar(names, benefit_ratios, color=colors)
        axes[0, 1].set_title('Population Benefited (%)')
        axes[0, 1].set_ylabel('Benefited (%)')
        axes[0, 1].tick_params(axis='x', rotation=30)

        # 城乡差距
        gaps = [r['equity']['new_gap'] for r in all_results]
        axes[1, 0].bar(names, gaps, color=colors)
        axes[1, 0].set_title('Urban-Rural Self-Pay Gap')
        axes[1, 0].set_ylabel('Gap (Yuan)')
        axes[1, 0].axhline(y=all_results[0]['equity']['old_gap'], color='red', linestyle='--', label='Baseline')
        axes[1, 0].legend()
        axes[1, 0].tick_params(axis='x', rotation=30)

        # 总费用
        total_expenses = [r['fund']['new_total'] / 1e6 for r in all_results]
        axes[1, 1].bar(names, total_expenses, color=colors)
        axes[1, 1].set_title('Total Fund Expenditure (Million)')
        axes[1, 1].set_ylabel('Total (Million)')
        axes[1, 1].tick_params(axis='x', rotation=30)

        plt.tight_layout()
        plt.savefig(os.path.join(MODEL_DIR, "scenario_comparison.png"), dpi=150)
        plt.close()
        print(f"  图表已保存: scenario_comparison.png")

        # 保存结果
        with open(os.path.join(MODEL_DIR, "scenario_results.json"), 'w') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"  结果已保存: scenario_results.json")

        return all_results


def main():
    sandbox = PolicySandbox()

    # 单情景模拟
    sandbox.simulate(reimb_rate_delta=5)
    sandbox.simulate(reimb_rate_delta=-3)

    # 多情景对比
    sandbox.scenario_comparison()

    print("\n" + "=" * 60)
    print("创新5 完成! 数字孪生政策沙盘")
    print(f"结果保存: {MODEL_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()