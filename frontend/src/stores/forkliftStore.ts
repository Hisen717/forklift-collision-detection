import { create } from 'zustand'

interface Forklift {
  id: string
  license_plate: string
  driver_id?: string
  driver_name?: string
  status: 'online' | 'offline' | 'maintenance' | 'alarm'
  location?: string
  battery_level?: number
  last_seen?: string
}

interface ForkliftStore {
  forklifts: Forklift[]
  setForklifts: (forklifts: Forklift[]) => void
  updateForklift: (id: string, data: Partial<Forklift>) => void
  addForklift: (forklift: Forklift) => void
  removeForklift: (id: string) => void
}

export const useForkliftStore = create<ForkliftStore>((set) => ({
  forklifts: [],

  setForklifts: (forklifts) => set({ forklifts }),

  updateForklift: (id, data) =>
    set((state) => ({
      forklifts: state.forklifts.map((f) =>
        f.id === id ? { ...f, ...data } : f
      ),
    })),

  addForklift: (forklift) =>
    set((state) => ({
      forklifts: [...state.forklifts, forklift],
    })),

  removeForklift: (id) =>
    set((state) => ({
      forklifts: state.forklifts.filter((f) => f.id !== id),
    })),
}))
