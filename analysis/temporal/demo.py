"""
示例脚本：完整的时序因果推理流程演示
"""

import torch
import numpy as np
from pathlib import Path

from .temporal_model import TemporalCausalModel
from .causal_chain import CausalChainDetector, EventClassifier
from .counterfactual import CounterfactualReasoning
from .attention_viz import TemporalAttentionVisualizer


def generate_synthetic_collision_sequence(seq_len: int = 100, feature_dim: int = 128):
    """
    生成合成的碰撞序列用于演示
    模拟：正常行驶 → 超速 → 急转弯 → 失控 → 碰撞
    """
    sequence = np.random.randn(seq_len, feature_dim) * 0.1

    # 正常行驶阶段 (0-30)
    sequence[0:30] += np.random.randn(30, feature_dim) * 0.05

    # 超速阶段 (30-50)
    sequence[30:50, :20] += 2.0  # 速度特征增加

    # 急转弯阶段 (50-70)
    sequence[50:70, 20:40] += 1.5  # 转向特征增加

    # 失控阶段 (70-90)
    sequence[70:90] += np.random.randn(20, feature_dim) * 0.5  # 增加噪声

    # 碰撞阶段 (90-100)
    sequence[90:100] += 3.0  # 所有特征剧烈变化

    return sequence


def main():
    """主演示函数"""
    print("=" * 80)
    print("时序因果推理模块 - 完整演示")
    print("=" * 80)

    # 创建输出目录
    output_dir = Path('demo_outputs')
    output_dir.mkdir(exist_ok=True)

    # 1. 生成合成数据
    print("\n[1/6] 生成合成碰撞序列...")
    sequence = generate_synthetic_collision_sequence(seq_len=100, feature_dim=128)
    print(f"✓ 序列形状: {sequence.shape}")

    # 2. 初始化模型
    print("\n[2/6] 初始化时序因果模型...")
    model = TemporalCausalModel(
        input_dim=128,
        hidden_dim=256,
        num_layers=2,
        num_causal_factors=10
    )
    model.eval()
    print("✓ 模型初始化完成")

    # 3. 时序特征提取和风险预测
    print("\n[3/6] 提取时序特征并预测风险...")
    sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0)

    with torch.no_grad():
        outputs = model(sequence_tensor)

    risk_score = outputs['risk_score'].item()
    attention_weights = outputs['attention_weights'].cpu().numpy()[0]
    critical_moments = outputs['critical_moments'].cpu().numpy()[0]
    temporal_features = outputs['temporal_features'].cpu().numpy()[0]

    print(f"✓ 风险分数: {risk_score:.4f}")
    print(f"✓ 最高注意力权重: {attention_weights.max():.4f} (时刻 {attention_weights.argmax()})")
    print(f"✓ 关键时刻数量: {(critical_moments > 0.5).sum()}")

    # 4. 因果链识别
    print("\n[4/6] 识别因果链...")
    detector = CausalChainDetector(confidence_threshold=0.5)
    event_classifier = EventClassifier(input_dim=512, num_events=8)

    events = detector.detect_events(
        torch.FloatTensor(temporal_features),
        event_classifier
    )
    print(f"✓ 检测到 {len(events)} 个事件")

    if len(events) > 0:
        causal_graph = detector.build_causal_graph(events, temporal_features)
        causal_chain = detector.identify_causal_chain(events, causal_graph)
        matched_pattern = detector.match_pattern(causal_chain)

        print(f"✓ 因果图节点数: {len(causal_graph.nodes())}")
        print(f"✓ 因果图边数: {len(causal_graph.edges())}")
        print(f"✓ 因果链长度: {len(causal_chain.events)}")
        print(f"✓ 因果链置信度: {causal_chain.chain_confidence:.4f}")
        if matched_pattern:
            print(f"✓ 匹配模式: {' → '.join(matched_pattern)}")

        # 打印因果链
        print("\n因果链详情:")
        for i, event in enumerate(causal_chain.events):
            marker = " [触发点]" if i == causal_chain.trigger_point else ""
            print(f"  {i+1}. t={event.timestamp:.0f} | {event.event_type} | 置信度={event.confidence:.3f}{marker}")

    # 5. 反事实推理
    print("\n[5/6] 执行反事实推理...")
    cf_reasoning = CounterfactualReasoning(model)

    best_intervention, best_time, best_scenario = cf_reasoning.find_optimal_intervention(
        torch.FloatTensor(sequence),
        search_window=(20, 80)
    )

    print(f"✓ 最优干预: {CounterfactualReasoning.INTERVENTIONS[best_intervention]}")
    print(f"✓ 最优时机: t={best_time}")
    print(f"✓ 原始风险: {best_scenario.original_risk:.4f}")
    print(f"✓ 反事实风险: {best_scenario.counterfactual_risk:.4f}")
    print(f"✓ 风险降低: {best_scenario.risk_reduction:.4f}")
    print(f"✓ 成功概率: {best_scenario.success_probability:.4f}")

    # 生成反事实序列
    cf_sequence, _ = cf_reasoning.generate_counterfactual(
        torch.FloatTensor(sequence),
        best_intervention,
        best_time
    )

    # 6. 可视化
    print("\n[6/6] 生成可视化...")
    visualizer = TemporalAttentionVisualizer()

    # 可视化注意力权重
    visualizer.visualize_attention_weights(
        attention_weights,
        critical_threshold=0.1,
        save_path=str(output_dir / 'attention_weights.png')
    )
    print(f"✓ 保存注意力权重图: {output_dir / 'attention_weights.png'}")

    # 可视化因果图
    if len(events) > 0:
        event_types = {e.timestamp: e.event_type for e in events}
        visualizer.visualize_causal_graph(
            causal_graph,
            event_types,
            save_path=str(output_dir / 'causal_graph.png')
        )
        print(f"✓ 保存因果图: {output_dir / 'causal_graph.png'}")

    # 可视化反事实对比
    with torch.no_grad():
        cf_outputs = model(cf_sequence.unsqueeze(0))
        cf_risk_curve = cf_outputs['risk_score'].cpu().numpy()[0]

    original_risk_curve = np.full(len(sequence), risk_score)
    cf_risk_curve_full = np.full(len(sequence), cf_risk_curve[0])

    visualizer.visualize_counterfactual_comparison(
        original_risk_curve,
        cf_risk_curve_full,
        best_time,
        CounterfactualReasoning.INTERVENTIONS[best_intervention],
        save_path=str(output_dir / 'counterfactual_comparison.png')
    )
    print(f"✓ 保存反事实对比图: {output_dir / 'counterfactual_comparison.png'}")

    # 可视化时序特征
    visualizer.visualize_temporal_features(
        temporal_features,
        attention_weights,
        save_path=str(output_dir / 'temporal_features.png')
    )
    print(f"✓ 保存时序特征图: {output_dir / 'temporal_features.png'}")

    # 总结
    print("\n" + "=" * 80)
    print("演示完成！")
    print("=" * 80)
    print(f"\n所有输出已保存到: {output_dir.absolute()}")
    print("\n关键发现:")
    print(f"  • 碰撞风险: {risk_score:.1%}")
    print(f"  • 检测到 {len(events)} 个关键事件")
    if len(events) > 0:
        print(f"  • 因果链置信度: {causal_chain.chain_confidence:.1%}")
    print(f"  • 推荐干预: {CounterfactualReasoning.INTERVENTIONS[best_intervention]} (t={best_time})")
    print(f"  • 预期风险降低: {best_scenario.risk_reduction:.1%}")
    print(f"  • 避免碰撞概率: {best_scenario.success_probability:.1%}")


if __name__ == '__main__':
    main()
