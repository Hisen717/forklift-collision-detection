import ReactECharts from 'echarts-for-react'
import { Card } from 'antd'

interface SafetyScoreGaugeProps {
  score: number
  title?: string
}

export default function SafetyScoreGauge({ score, title = '安全评分' }: SafetyScoreGaugeProps) {
  const option = {
    series: [
      {
        type: 'gauge',
        startAngle: 180,
        endAngle: 0,
        min: 0,
        max: 100,
        splitNumber: 10,
        axisLine: {
          lineStyle: {
            width: 30,
            color: [
              [0.3, '#ff4d4f'],
              [0.7, '#faad14'],
              [1, '#52c41a'],
            ],
          },
        },
        pointer: {
          itemStyle: {
            color: 'auto',
          },
        },
        axisTick: {
          distance: -30,
          length: 8,
          lineStyle: {
            color: '#fff',
            width: 2,
          },
        },
        splitLine: {
          distance: -30,
          length: 30,
          lineStyle: {
            color: '#fff',
            width: 4,
          },
        },
        axisLabel: {
          color: 'auto',
          distance: 40,
          fontSize: 14,
        },
        detail: {
          valueAnimation: true,
          formatter: '{value}',
          color: 'auto',
          fontSize: 30,
          offsetCenter: [0, '70%'],
        },
        data: [{ value: score, name: title }],
      },
    ],
  }

  return (
    <Card>
      <ReactECharts option={option} style={{ height: 300 }} />
    </Card>
  )
}
