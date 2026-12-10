import { create } from 'zustand'

interface Collision {
  id: string
  forklift_id: string
  driver_id: string
  severity: 'low' | 'medium' | 'high' | 'critical'
  timestamp: string
  location: string
  reason?: string
  video_url?: string
}

interface CollisionStore {
  collisions: Collision[]
  realtimeAlerts: Collision[]
  addCollision: (collision: Collision) => void
  addRealtimeAlert: (collision: Collision) => void
  removeRealtimeAlert: (id: string) => void
  clearRealtimeAlerts: () => void
  setCollisions: (collisions: Collision[]) => void
}

export const useCollisionStore = create<CollisionStore>((set) => ({
  collisions: [],
  realtimeAlerts: [],

  addCollision: (collision) =>
    set((state) => ({
      collisions: [collision, ...state.collisions],
    })),

  addRealtimeAlert: (collision) =>
    set((state) => ({
      realtimeAlerts: [collision, ...state.realtimeAlerts].slice(0, 10),
    })),

  removeRealtimeAlert: (id) =>
    set((state) => ({
      realtimeAlerts: state.realtimeAlerts.filter((alert) => alert.id !== id),
    })),

  clearRealtimeAlerts: () =>
    set({ realtimeAlerts: [] }),

  setCollisions: (collisions) =>
    set({ collisions }),
}))
