using XCALibre
using LinearAlgebra
# TKEBudget against manufactured statistics. Two samples U = ⟨U⟩ ± u' with
#   U = (γy ± (c + g y), ± d, 0),  ∂U/∂y = γ ± g,  p = ± q x
# and a uniform eddy viscosity give, in the interior of a uniform mesh,
#   production          = -(c + g y) d γ
#   dissipation         = -ν g²
#   diffusion_viscous   =  ν g²        (k = ((c + g y)² + d²)/2)
#   dissipation_SGS     = -νₜ g²       (τ' = -νₜ(∇u' + ∇u'ᵀ) and ∇u' has one off-diagonal entry)
#   diffusion_SGS       =  νₜ g²       (⟨u'ᵢτ'ᵢy⟩ = -νₜ g (c + g y))
#   diffusion_pressure  = -q (c + g y)
# and zero convection (k varies along y, ⟨U⟩ is along x) and turbulent diffusion (the third
# moment of a symmetric fluctuation vanishes).

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
mesh = UNV2D_mesh(joinpath(grids_dir, "quad40.unv"), scale=0.001)
backend = CPU()
hardware = Hardware(backend=backend, workgroup=1024)
mesh_dev = adapt(backend, mesh)

nu, nut = 1e-3, 5e-3
c, d, γ, g, q = 0.3, 0.2, 2.0, 0.5, 1.5

function tke_case(turbulence, UBCs)
    model = Physics(
        time = Transient(),
        fluid = Fluid{Incompressible}(nu=nu),
        turbulence = turbulence,
        energy = Energy{Isothermal}(),
        domain = mesh_dev)
    BCs = assign(region=mesh_dev, (
        U = UBCs,
        p = [Zerogradient(:inlet), Zerogradient(:outlet), Zerogradient(:top), Zerogradient(:bottom)]))
    U = model.momentum.U
    gradU = Grad{Gauss}(U)
    S = StrainRate(gradU, XCALibre.T(gradU), U, FaceVectorField(mesh_dev))
    config = (hardware=hardware, runtime=(write_interval=-1,), boundaries=BCs, schemes=(p=Schemes(),))
    model, S, config
end

x = [cell.centre[1] for cell ∈ mesh.cells]
y = [cell.centre[2] for cell ∈ mesh.cells]
volumes = [cell.volume for cell ∈ mesh.cells]

function sample!(tke, model, S, config, iterations; samples=iterations)
    (; U, p) = model.momentum
    for iter ∈ 1:samples
        s = isodd(iter) ? 1.0 : -1.0
        @. U.x.values = γ*y + s*(c + g*y)
        @. U.y.values = s*d
        @. p.values = s*q*x
        S.gradU.result.xy.values .= γ + s*g
        runtime_postprocessing!(tke, iter, iterations, S, iter*0.1, config)
    end
end

# The Laplacian of the U equation applied to one component, every boundary a wall (value 0)
function wall_laplacian(v)
    out = zeros(length(mesh.cells))
    nb = length(mesh.boundary_cellsID)
    for (f, face) ∈ enumerate(mesh.faces)
        gf = mesh.face_gDiff[f]
        c1, c2 = face.ownerCells
        if f ≤ nb
            out[c1] -= gf*v[c1]
        else
            out[c1] += gf*(v[c2] - v[c1])
            out[c2] -= gf*(v[c2] - v[c1])
        end
    end
    out ./ volumes
end

interior = setdiff(1:length(mesh.cells), mesh.boundary_cellsID)
zerogradient = [Zerogradient(:inlet), Zerogradient(:outlet), Zerogradient(:top), Zerogradient(:bottom)]

@testset "TKEBudget manufactured statistics" begin
    # the expected values assume a uniform mesh
    @test maximum(volumes) - minimum(volumes) < 1e-10*maximum(volumes)

    model, S, config = tke_case(LES{Smagorinsky}(), zerogradient)
    model.turbulence.nut.values .= nut
    iterations = 4
    tke = convert_time_to_iterations(TKEBudget(model), model, 0.1, iterations)
    @test (tke.start, tke.stop, tke.update_interval) == (1, iterations, 1)

    # terms are evaluated on write iterations and on the last one only
    sample!(tke, model, S, config, iterations; samples=iterations - 1)
    @test all(iszero, tke.production.values)
    tke = convert_time_to_iterations(TKEBudget(model), model, 0.1, iterations)
    sample!(tke, model, S, config, iterations)

    @test tke.production.values ≈ @. -(c + g*y)*d*γ
    @test tke.dissipation_SGS.values ≈ fill(-nut*g^2, length(mesh.cells))
    @test tke.k.values ≈ @. ((c + g*y)^2 + d^2)/2
    @test tke.dissipation.values[interior] ≈ fill(-nu*g^2, length(interior))
    @test tke.diffusion_viscous.values[interior] ≈ fill(nu*g^2, length(interior))
    @test tke.diffusion_SGS.values[interior] ≈ fill(nut*g^2, length(interior))
    @test tke.diffusion_pressure.values[interior] ≈ @. -q*(c + g*y[interior])
    tol = 1e-10
    @test maximum(abs, tke.diffusion_turbulent.values) < tol
    @test maximum(abs, tke.convection.values) < tol

    # one output field per term, also from a vector of post-processing objects
    args = XCALibre.IOFormats.build_args([FieldAverage(model.momentum.U; name="U_mean"), tke])
    @test first.(args) == ("U_mean", tke.names...)
    @test last.(args)[2:end] == (tke.convection, tke.production, tke.diffusion_pressure,
        tke.diffusion_turbulent, tke.diffusion_viscous, tke.diffusion_SGS, tke.dissipation,
        tke.dissipation_SGS)

    # the gradient of p must be taken as the case takes it
    model, S, config = tke_case(LES{Smagorinsky}(), zerogradient)
    tke = convert_time_to_iterations(TKEBudget(model; pressure_gradient=Midpoint), model, 0.1, iterations)
    @test_throws ArgumentError sample!(tke, model, S, config, iterations)
end

@testset "TKEBudget laminar model, walls and averaging window" begin
    walls = [Wall(:inlet, [0.0, 0.0, 0.0]), Wall(:outlet, [0.0, 0.0, 0.0]),
        Wall(:top, [0.0, 0.0, 0.0]), Wall(:bottom, [0.0, 0.0, 0.0])]
    model, S, config = tke_case(RANS{Laminar}(), walls)
    iterations = 6
    # window: iterations 3 to 6 (an even number of samples, so the mean is exact)
    tke = convert_time_to_iterations(TKEBudget(model; start=0.3), model, 0.1, iterations)
    @test (tke.start, tke.stop, tke.update_interval) == (3, iterations, 1)
    sample!(tke, model, S, config, iterations)

    @test tke.production.values ≈ @. -(c + g*y)*d*γ
    @test tke.dissipation.values[interior] ≈ fill(-nu*g^2, length(interior))
    @test all(iszero, tke.dissipation_SGS.values) # no modelled stress
    @test all(iszero, tke.diffusion_SGS.values)

    # viscous diffusion + dissipation is exactly what the viscous term of the U equation does to k,
    # ν⟨u'ᵢ Lu'ᵢ⟩ = ν(⟨Uᵢ LUᵢ⟩ - ⟨Uᵢ⟩⟨LUᵢ⟩)
    Ux = [@. γ*y + s*(c + g*y) for s ∈ (1, -1)]
    Uy = [fill(s*d, length(y)) for s ∈ (1, -1)]
    LUx, LUy = wall_laplacian.(Ux), wall_laplacian.(Uy)
    ULU = sum(Ux[j] .* LUx[j] .+ Uy[j] .* LUy[j] for j ∈ 1:2)/2
    reference = @. nu*(ULU - γ*y*(LUx[1] + LUx[2])/2) # ⟨U⟩ = (γy, 0)
    @test tke.diffusion_viscous.values .+ tke.dissipation.values ≈ reference
    # the dissipation is a sink everywhere, and the viscous diffusion moves k without a flux
    # through the walls (u' = 0 there), so it integrates to zero
    @test all(≤(0), tke.dissipation.values)
    @test abs(dot(tke.diffusion_viscous.values, volumes)) < 1e-10*sum(abs, tke.diffusion_viscous.values .* volumes)
    wall_cells = unique(mesh.boundary_cellsID)
    @test maximum(abs, tke.diffusion_viscous.values[wall_cells]) > 1e-6
    @test all(isfinite, tke.convection.values)

    @test_throws ArgumentError TKEBudget(model; names=["a", "b"])
end
