import ReactECharts from 'echarts-for-react'
import { Card } from 'antd'

interface BehaviorData {
  date: string
  speed_violations: number
  harsh_braking: number
  sharp_turns: number
  safe_distance_violations: number
}

interface DrivingBehaviorChartProps {
  data: BehaviorData[]
  title?: string
}

export default function DrivingBehaviorChart({ data, title = '驾驶行为分析' }: DrivingBehaviorChartProps) {
  const option = {
    title: { text: title },
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
    },
    legend: {
      data: ['超速', '急刹车', '急转弯', '安全距离不足'],
    },
    grid: {
      left: '3%',
      right: '4%',
      bottom: '3%',
      containLabel: true,
    },
    xAxis: {
      type: 'category',
      data: data.map(d => d.date),
    },
    yAxis: {
      type: 'value',
    },
    series: [
      {
        name: '超速',
        type: 'bar',
        stack: 'total',
        data: data.map(d => d.speed_violations),
        itemStyle: { color: '#ff4d4f' },
      },
      {
        name: '急刹车',
        type: 'bar',
        stack: 'total',
        data: data.map(d => d.harsh_braking),
        itemStyle: { color: '#ff7a45' },
      },
      {
        name: '急转弯',
        type: 'bar',
        stack: 'total',
        data: data.map(d => d.sharp_turns),
        itemStyle: { color: '#ffa940' },
      },
      {
        name: '安全距离不足',
        type: 'bar',
        stack: 'total',
        data: data.map(d => d.safe_distance_violations),
        itemStyle: { color: '#ffc53d' },
      },
    ],
  }

  return (
    <Card>
      <ReactECharts option={option} style={{ height: 400 }} />
    </Card>
  )
}
